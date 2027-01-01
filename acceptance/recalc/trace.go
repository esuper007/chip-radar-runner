// recalc -trace <file> also writes every figure of every day (float32, stock by stock), to find where two programs part.
package main

import (
	"bufio"
	"encoding/binary"
	"os"
)

func (m *Market) trace(path string, R *RuleDef) {
	f, _ := os.Create(path)
	w := bufio.NewWriterSize(f, 1<<20)
	put := func(name string, a Mat) {
		binary.Write(w, binary.LittleEndian, int32(len(name)))
		w.WriteString(name)
		binary.Write(w, binary.LittleEndian, []int32{int32(len(a)), int32(len(m.G.Cal))})
		for _, r := range a {
			x := make([]float32, len(r))
			for i, v := range r {
				x[i] = float32(v)
			}
			binary.Write(w, binary.LittleEndian, x)
		}
	}
	for k, a := range m.V {
		put("V_"+k, a)
	}
	for k, a := range m.P {
		put("P_"+k, a)
	}
	for k, a := range m.Tot {
		put("T_"+k, a)
	}
	put("px", m.Px)
	put("ret", m.Ret)
	put("value", m.Value)
	put("ew", Mat{m.Ew})
	if m.Core >= 0 {
		put("core", Mat{m.CoreW})
	}
	w.Flush()
	f.Close()
}
