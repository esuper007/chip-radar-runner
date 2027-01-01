// Runs inside the page (acceptance/page.py). Opens every stock and reads what a viewer would read; what it should say is worked out
// here from the data files alone, without using any function of the page.
async ({market, codes, ver, key}) => {
  const J = async u => (await fetch(u)).json(), bad = {}, seen = {n: 0, labels: 0};
  const say = (k, c, x) => { (bad[k] ??= {n: 0, some: []}).n++; if (bad[k].some.length < 8) bad[k].some.push(c + ": " + x); };
  const sum = await J(`data/${market}/summary.js`), scr = await J(`data/${market}/screen.js`), by = new Map(scr.rows.map(r => [r.c, r])), v = sum.v?.[ver], b = v?.book[key], n = key.slice(1);
  const T = q => (document.querySelector(q)?.innerText || "").replace(/\s+/g, " ").trim(), wait = ms => new Promise(r => setTimeout(r, ms));
  const btn = document.createElement("button"); btn.style.display = "none"; document.body.append(btn);
  const f = (x, d) => { const p = 10 ** d, y = Math.round(x * p) / p; return (y === 0 ? 0 : y).toLocaleString("en-US", {minimumFractionDigits: d, maximumFractionDigits: d}); };
  const sg = x => x == null ? "—" : (Math.round(x * 1000) / 1000 > 0 ? "+" : "") + f(x * 100, 1) + "%";
  const close = (a, x, d) => Math.abs(a - x) <= .5 * 10 ** -d + 1e-9;
  const nums = s => (s.match(/[-+]?\d[\d,]*(?:\.\d+)?/g) || []).map(z => +z.replace(/,/g, ""));
  for (const c of codes || scr.rows.map(r => r.c)){
    const r = by.get(c); btn.dataset.open = c; btn.dataset.m = market; btn.click();
    let i = 0; while (document.getElementById("drawer").hidden && i++ < 400) await wait(5);
    const all = document.getElementById("sheet").innerText; seen.n++;
    const g = all.split(r.n).join("").match(/undefined|NaN|null|Infinity|\[object|�/); if (g) say("broken text", c, g[0]);
    if (T("#dT") !== r.n.replace(/\s+/g, " ").trim()) say("name", c, T("#dT"));
    const head = T("#sheet header"), px = nums(head.split("收盤")[1] || "");
    if (!close(px[0], r.px, r.px >= 1000 ? 0 : 2)) say("close", c, px[0] + " / " + r.px);
    if (r.ch != null && !head.includes(sg(r.ch))) say("change of the day", c, head.slice(-40));
    const ref = [...document.querySelectorAll("#sheet table tbody tr")].map(x => [...x.cells].map(y => y.innerText.trim()));
    for (const q of sum.ref){
      const row = ref.find(x => x[0] === q.label);
      if (r.f[q.k] == null){ if (row) say("empty figure is shown", c, q.label); continue; }
      if (!row){ say("figure is left out", c, q.label); continue; }
      if (!close(nums(row[1])[0], r.f[q.k], q.nd) || q.unit && !row[1].includes(q.unit)) say("reference figure", c, q.label + " " + row[1]);
      if (row[2] !== String(r.p[q.k] ?? "—")) say("reference percentile", c, q.label + " " + row[2]);
    }
    if (v){
      const k = r.k[ver][0], core = sum.rule.core?.c === c, pill = T("#sheet .verdict .pill").replace("持有的話：", ""), txt = T("#sheet .verdict .txt"), strong = T("#sheet .verdict strong");
      if (strong !== String(k ?? "—")) say("total", c, strong);
      const must = v.gates.map(x => sum.gates[x].must).filter(Boolean), fade = must.some(x => r.v[x.k] != null && r.v[x.k] <= 0);
      const want = core ? "照指數比重放" : k == null && r.ok && v.gates.some(x => r.g[x] == null && sum.gates[x].need !== false && !sum.gates[x].free) ? "缺資料，換股日再看" : k == null ? (r.k[ver][1] != null ? "當天沒有評分" : "沒有評分") : fade ? "換掉" : k >= 100 - sum.rule.keep ? "續抱" : k >= 100 - v.exit ? "下次換股日賣" : "換掉";
      if (pill !== want) say("what to do with it", c, pill + " / " + want);
      if (k != null && !txt.includes(`總分贏過 ${k}% 的股票，5 日前 ${r.k[ver][2] ?? "—"}、20 日前 ${r.k[ver][3] ?? "—"}`)) say("sentence about the total", c, txt);
      const fails = [], open = [];
      [...document.querySelectorAll("#sheet .gate")].forEach((el, i) => {
        const id = v.gates[i], G = sum.gates[id], x = r.g[id], t = el.querySelector(".n").innerText.trim(), free = G.need === false; seen.labels++;
        const dead = !!G.must && r.v[G.must.k] != null && r.v[G.must.k] <= 0, pass = x == null ? !!G.free : x >= G.floor;
        const lab = x == null ? "—" : free ? `${x} 只影響名次` : pass && !dead ? `${x} 過關` : `${x} 沒過`;
        if (t !== lab) say("label of a gate", c, G.name + " " + t + " / " + lab);
        if (!free && (!pass || dead)) (x == null ? open : fails).push(G.name);
        const dd = [...el.querySelectorAll("dd")].map(y => y.innerText.trim()), ins = [...G.inputs, ...(G.must ? [G.must] : [])];
        ins.forEach((q, j) => { const y = r.v[q.k]; if (y == null ? dd[j] !== "—" : !close(nums(dd[j])[0], y, q.nd) || !dd[j].includes(q.unit)) say("fact of a gate", c, q.label + " " + dd[j] + " / " + y); });
      });
      const held = b.held.find(h => h.c === c), w = b.wait.indexOf(c);
      if (k != null && !core){
        if (held){ if (!txt.includes("模型") || !txt.includes(sg(held.r))) say("held by the model", c, txt); }
        else if (w >= 0){ if (!txt.startsWith(`候補名單第 ${w + 1} 名`)) say("place on the waiting list", c, txt); if (fails.length || open.length) say("on the waiting list without passing", c, fails + open); }
        else {
          if (txt.includes("候補名單第")) say("place on the waiting list", c, txt);
          for (const q of fails) if (!txt.includes(`「${q}」`)) say("reason is missing", c, q + " / " + txt);
          for (const q of v.gates.map(z => sum.gates[z].name)) if (txt.includes(`「${q}」`) && !fails.includes(q) && !open.includes(q) && !txt.includes("都過")) say("wrong reason", c, q + " / " + txt);
          if (!fails.length && !open.length && !/都過|處置中|每一關/.test(txt)) say("no reason is given", c, txt);
        }
      }
      const st = k != null && sum.study?.v?.[ver]?.states?.[v.list[n].includes(c) ? "list" : k > 95 ? "a" : k >= 85 ? "b" : k >= 60 ? "c" : k >= 40 ? "d" : k > 20 ? "e" : "f"];
      if (st){ const tr = ref.find(x => x[0] === "一季"); if (!tr || tr[1] !== sg(st["60"].all.x) || nums(tr[2])[0] !== Math.round(st["60"].all.beat * 100)) say("what happened to such stocks later", c, tr?.join(" ")); }
    }
    document.getElementById("dX").click();
  }
  btn.remove(); return {bad, seen};
}
