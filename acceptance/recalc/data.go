// Raw files and the few matrix operations the rule is defined with. Written from the definitions in acceptance/SPEC.md,
// without looking anything up in pipeline/: the point of this program is to be a second opinion.
package main

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/parquet-go/parquet-go"
)

var nan = math.NaN()

func fin(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }

// ---------------------------------------------------------------- texts are kept once
type Dict struct {
	id   map[string]int32
	name []string
}

func NewDict() *Dict { return &Dict{id: map[string]int32{}} }
func (d *Dict) Of(b []byte) int32 {
	if i, ok := d.id[string(b)]; ok {
		return i
	}
	s := string(b)
	i := int32(len(d.name))
	d.id[s], d.name = i, append(d.name, s)
	return i
}
func (d *Dict) Find(s string) int32 {
	if i, ok := d.id[s]; ok {
		return i
	}
	return -1
}

var words = NewDict() // codes, names, markets

type Table struct {
	N    int
	Date []int32 // days since 1970, -1 = none
	Num  map[string][]float64
	Str  map[string][]int32
	Day  map[string][]int32 // further date columns
}

func (t *Table) Code() []int32 { return t.Str["code"] }

var yearFile = regexp.MustCompile(`_\d+\.parquet$`)

// Load reads all year files of a dataset in the order of the years. A dataset that does not exist has no rows.
func Load(dir, ds string, cols ...string) *Table {
	t := &Table{Num: map[string][]float64{}, Str: map[string][]int32{}, Day: map[string][]int32{}}
	all, _ := filepath.Glob(filepath.Join(dir, ds+"_*.parquet"))
	var files []string
	for _, f := range all {
		if yearFile.ReplaceAllString(filepath.Base(f), "") == ds {
			files = append(files, f)
		}
	}
	sort.Strings(files)
	want := map[string]bool{}
	for _, c := range cols {
		want[c] = true
	}
	for _, f := range files {
		readFile(f, want, t)
	}
	return t
}

func readFile(path string, want map[string]bool, t *Table) {
	f, err := os.Open(path)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	st, _ := f.Stat()
	p, err := parquet.OpenFile(f, st.Size())
	if err != nil {
		panic(fmt.Errorf("%s: %w", path, err))
	}
	n0, rows := t.N, int(p.NumRows())
	got := map[string]bool{}
	for ci, fld := range p.Schema().Fields() {
		name := fld.Name()
		if name != "date" && !want[name] {
			continue
		}
		got[name] = true
		div := 0.0
		if lt := fld.Type().LogicalType(); lt != nil && lt.Timestamp != nil {
			switch {
			case lt.Timestamp.Unit.Millis != nil:
				div = 864e5
			case lt.Timestamp.Unit.Micros != nil:
				div = 864e8
			default:
				div = 864e11
			}
		}
		kind := fld.Type().Kind()
		var ds, ss []int32
		var ns []float64
		switch {
		case div > 0:
			ds = make([]int32, 0, rows)
		case kind == parquet.ByteArray:
			ss = make([]int32, 0, rows)
		default:
			ns = make([]float64, 0, rows)
		}
		buf := make([]parquet.Value, 2048)
		for _, rg := range p.RowGroups() {
			pages := rg.ColumnChunks()[ci].Pages()
			for {
				pg, e := pages.ReadPage()
				if e != nil {
					break
				}
				vr := pg.Values()
				for {
					k, e := vr.ReadValues(buf)
					for _, v := range buf[:k] {
						switch {
						case div > 0:
							if v.IsNull() {
								ds = append(ds, -1)
							} else {
								ds = append(ds, int32(math.Floor(float64(v.Int64())/div)))
							}
						case kind == parquet.ByteArray:
							if v.IsNull() {
								ss = append(ss, -1)
							} else {
								ss = append(ss, words.Of(v.ByteArray()))
							}
						case v.IsNull():
							ns = append(ns, nan)
						case kind == parquet.Double:
							ns = append(ns, v.Double())
						case kind == parquet.Float:
							ns = append(ns, float64(v.Float()))
						case kind == parquet.Boolean:
							if v.Boolean() {
								ns = append(ns, 1)
							} else {
								ns = append(ns, 0)
							}
						case kind == parquet.Int32:
							ns = append(ns, float64(v.Int32()))
						default:
							ns = append(ns, float64(v.Int64()))
						}
					}
					if e != nil {
						break
					}
				}
			}
			pages.Close()
		}
		switch {
		case name == "date":
			t.Date = append(t.Date, ds...)
		case ds != nil:
			t.Day[name] = append(padI(t.Day[name], n0), ds...)
		case ss != nil:
			t.Str[name] = append(padI(t.Str[name], n0), ss...)
		default:
			t.Num[name] = append(padF(t.Num[name], n0), ns...)
		}
	}
	t.N += rows
	for c := range want { // a column that this year does not have
		if got[c] {
			continue
		}
		if x, ok := t.Num[c]; ok {
			t.Num[c] = padF(x, t.N)
		} else if x, ok := t.Str[c]; ok {
			t.Str[c] = padI(x, t.N)
		} else if x, ok := t.Day[c]; ok {
			t.Day[c] = padI(x, t.N)
		}
	}
}

func padI(x []int32, n int) []int32 {
	for len(x) < n {
		x = append(x, -1)
	}
	return x
}
func padF(x []float64, n int) []float64 {
	for len(x) < n {
		x = append(x, nan)
	}
	return x
}

// ---------------------------------------------------------------- calendar and one stock's history
type Mat [][]float64 // stock x session

type Grid struct {
	Cal   []int32
	Codes []int32
	Col   map[int32]int // code -> row of Mat
	at    map[int32]int // day -> session
}

func NewGrid(days map[int32]bool, codes []int32) *Grid {
	g := &Grid{Codes: codes, Col: map[int32]int{}, at: map[int32]int{}}
	for d := range days {
		g.Cal = append(g.Cal, d)
	}
	sort.Slice(g.Cal, func(a, b int) bool { return g.Cal[a] < g.Cal[b] })
	for i, d := range g.Cal {
		g.at[d] = i
	}
	for i, c := range codes {
		g.Col[c] = i
	}
	return g
}

// From gives the first session on or after a day (len(Cal) when there is none).
func (g *Grid) From(d int32) int {
	return sort.Search(len(g.Cal), func(i int) bool { return g.Cal[i] >= d })
}

func (g *Grid) New() Mat {
	m := make(Mat, len(g.Codes))
	a := make([]float64, len(g.Codes)*len(g.Cal))
	for i := range a {
		a[i] = nan
	}
	for i := range m {
		m[i], a = a[:len(g.Cal):len(g.Cal)], a[len(g.Cal):]
	}
	return m
}

// Wide puts a column on the sessions. A value stays valid for `keep` further rows of the union of sessions and report days
// (-1: for ever). Of two rows with the same day and code the later one counts; rows without a value do not exist.
func (g *Grid) Wide(t *Table, col string, keep int) Mat { return g.WideOn(t, t.Date, t.Num[col], keep) }

func (g *Grid) WideOn(t *Table, date []int32, val []float64, keep int) Mat {
	m := g.New()
	if t.N == 0 || val == nil {
		return m
	}
	if keep == 0 {
		for i, d := range date {
			if s, ok := g.at[d]; ok && !math.IsNaN(val[i]) {
				if r, ok := g.Col[t.Code()[i]]; ok {
					m[r][s] = val[i]
				}
			}
		}
		return m
	}
	set := map[int32]bool{}
	for i, d := range date {
		if !math.IsNaN(val[i]) && d >= 0 {
			set[d] = true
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
	pos := make(map[int32]int32, len(un))
	for i, d := range un {
		pos[d] = int32(i)
	}
	type ob struct {
		p int32
		v float64
	}
	obs := make([][]ob, len(g.Codes))
	for i, d := range date {
		if math.IsNaN(val[i]) || d < 0 {
			continue
		}
		if r, ok := g.Col[t.Code()[i]]; ok {
			obs[r] = append(obs[r], ob{pos[d], val[i]})
		}
	}
	cp := make([]int32, len(g.Cal))
	for i, d := range g.Cal {
		cp[i] = pos[d]
	}
	for r, o := range obs {
		sort.SliceStable(o, func(a, b int) bool { return o[a].p < o[b].p })
		k := -1
		for s := range g.Cal {
			for k+1 < len(o) && o[k+1].p <= cp[s] {
				k++
			}
			if k >= 0 && (keep < 0 || int(cp[s]-o[k].p) <= keep) {
				m[r][s] = o[k].v
			}
		}
	}
	return m
}

// Known tells on which sessions the file of a group (an exchange) was there, at most `keep` sessions old.
func (g *Grid) Known(t *Table, group func(i int) int, groups, keep int) [][]bool {
	out := make([][]bool, groups)
	for k := range out {
		out[k] = make([]bool, len(g.Cal))
	}
	cnt := make([]map[int32]int, groups)
	for k := range cnt {
		cnt[k] = map[int32]int{}
	}
	for i, d := range t.Date {
		if k := group(i); k >= 0 {
			cnt[k][d]++
		}
	}
	for k := range out {
		for d, n := range cnt[k] {
			if n < 50 {
				continue
			}
			if s := g.From(d); s < len(g.Cal) {
				for j := s; j <= s+keep && j < len(g.Cal); j++ {
					out[k][j] = true
				}
			}
		}
	}
	return out
}

// ---------------------------------------------------------------- windows over one history; the window ends today
func rollSum(x []float64, n, least int) []float64 {
	out := make([]float64, len(x))
	for t := range x {
		s, k := 0.0, 0
		for i := max(0, t-n+1); i <= t; i++ {
			if v := x[i]; v == v {
				s += v
				k++
			}
		}
		if k >= max(least, 1) || least == 0 && k > 0 {
			out[t] = s
		} else {
			out[t] = nan
		}
	}
	return out
}

func rollMax(x []float64, n, least int) []float64 {
	out := make([]float64, len(x))
	for t := range x {
		m, k := math.Inf(-1), 0
		for i := max(0, t-n+1); i <= t; i++ {
			if v := x[i]; v == v {
				m = math.Max(m, v)
				k++
			}
		}
		if k >= least {
			out[t] = m
		} else {
			out[t] = nan
		}
	}
	return out
}

func rollStd(x []float64, n, least int) []float64 {
	out := make([]float64, len(x))
	for t := range x {
		s, k := 0.0, 0
		lo := max(0, t-n+1)
		for i := lo; i <= t; i++ {
			if v := x[i]; v == v {
				s += v
				k++
			}
		}
		out[t] = nan
		if k < least || k < 2 {
			continue
		}
		m, q := s/float64(k), 0.0
		for i := lo; i <= t; i++ {
			if v := x[i]; v == v {
				q += (v - m) * (v - m)
			}
		}
		out[t] = math.Sqrt(q / float64(k-1))
	}
	return out
}

func carry(x []float64, keep int) []float64 { // last value, at most `keep` sessions old (-1: for ever)
	out := make([]float64, len(x))
	last, at := nan, -1
	for t, v := range x {
		if v == v {
			last, at = v, t
		}
		if at >= 0 && (keep < 0 || t-at <= keep) {
			out[t] = last
		} else {
			out[t] = nan
		}
	}
	return out
}

func back(x []float64, t, n int) float64 {
	if t < n {
		return nan
	}
	return x[t-n]
}

func diffN(x []float64, n int) []float64 {
	out := make([]float64, len(x))
	for t := range x {
		out[t] = x[t] - back(x, t, n)
	}
	return out
}

func growth(x []float64, n int) []float64 { // per cent
	out := make([]float64, len(x))
	for t := range x {
		if p := back(x, t, n); p != 0 {
			out[t] = same((x[t]/p-1)*100, 4)
		} else {
			out[t] = nan
		}
	}
	return out
}

func shift(x []float64, n int) []float64 {
	out := make([]float64, len(x))
	for t := range x {
		out[t] = back(x, t, n)
	}
	return out
}

func same(x float64, nd int) float64 { // equal to `nd` decimals = equal; exact halves go up
	p := math.Pow(10, float64(nd))
	return math.Floor(x*p+0.5+1e-5) / p
}

// ---------------------------------------------------------------- share of the market that is worse (ties: the middle)
func rankDay(v []float64, use func(j int) bool, out []float64, idx []int) []int {
	idx = idx[:0]
	for j := range v {
		out[j] = nan
		if fin(v[j]) && use(j) {
			idx = append(idx, j)
		}
	}
	sort.Slice(idx, func(a, b int) bool { return v[idx[a]] < v[idx[b]] })
	n := float64(len(idx))
	for a := 0; a < len(idx); {
		b := a
		for b+1 < len(idx) && v[idx[b+1]] == v[idx[a]] {
			b++
		}
		r := (float64(a+b)/2 + 1) / n
		for ; a <= b; a++ {
			out[idx[a]] = r
		}
	}
	return idx
}

func iso(d int32) string {
	z := int64(d) + 719468
	era := z / 146097
	doe := z - era*146097
	yoe := (doe - doe/1460 + doe/36524 - doe/146096) / 365
	y := yoe + era*400
	doy := doe - (365*yoe + yoe/4 - yoe/100)
	mp := (5*doy + 2) / 153
	dd := doy - (153*mp+2)/5 + 1
	m := mp + 3
	if m > 12 {
		m -= 12
	}
	if m <= 2 {
		y++
	}
	return fmt.Sprintf("%04d-%02d-%02d", y, m, dd)
}

func dayOf(y, m, d int) int32 {
	if m <= 2 {
		y--
	}
	era := y / 400
	yoe := y - era*400
	mp := (m + 9) % 12
	doy := (153*mp+2)/5 + d - 1
	doe := yoe*365 + yoe/4 - yoe/100 + doy
	return int32(era*146097 + doe - 719468)
}

func parseDay(s string) int32 {
	var y, m, d int
	fmt.Sscanf(strings.TrimSpace(s), "%d-%d-%d", &y, &m, &d)
	return dayOf(y, m, d)
}

func ymd(d int32) (int, int, int) {
	var y, m, q int
	fmt.Sscanf(iso(d), "%d-%d-%d", &y, &m, &q)
	return y, m, q
}
