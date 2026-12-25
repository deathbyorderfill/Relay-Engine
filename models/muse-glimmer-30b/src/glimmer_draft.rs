//! DFlash-2 drafter for Muse Glimmer 1.5 (NVFP4 package): 5 layers over the target's hidden states after layers 1, 13, 25, 37, 49. One pass
//! proposes a whole block; attention inside the block is bidirectional; the candidate selector walks 16 candidates per position.
//! Only proposes: the target verifies, so nothing here can change the output distribution.
use crate::args;
use crate::cuda::{self, DBuf, Graph, Pinned};
use crate::glimmer::{env_usize, Ahead, Glimmer, Lin, Meta, Reads, AROWS, D, DROWS, I, R, TROWS, VOCAB, WIN};
use crate::glimmer_look::{self, Look};
use crate::glimmer_net::RANK;
use crate::glimmer_tree::{Block, Books};
use crate::safetensors::View;
use crate::tc::{BF16, FP4};
use crate::weights::Weights;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

const MASK: i32 = 201818;
const NL: usize = 5;
/// candidates per position: at least LEAST, about WANT, never more than LIST (room on the GPU); a position with no such cut ends the draft
const LEAST: usize = 16;
const WANT: usize = 96;
const NKV: usize = 8;
const LIST: usize = 256;

struct Layer { n1: u64, n2: u64, acb: u64, acp: Lin, mcb: u64, mcp: Lin, q: Lin, k: Lin, v: Lin, o: Lin, qn: u64, kn: u64, gate: Lin, up: Lin, down: Lin }
/// One block to draft: after the pending token `tok` at `pos`
pub struct Req { pub slot: usize, pub pos: usize, pub tok: u32 }

pub struct Drafter {
    _w: Weights, fc: Lin, hn: u64, layers: Vec<Layer>, norm: u64, sel: Lin, pub books: Books,
    sub_head: Option<(Lin, Vec<u32>)>, look: Option<Look>, _tiles: Vec<DBuf>, ahead: Option<[Ahead; 3]>,       // reading ahead: for a draft, for taking over rows, for both in a row
    kc: Vec<DBuf>, vc: Vec<DBuf>, pub cap: usize, ma: Meta, mc: Meta, md: Meta, graphs: RefCell<HashMap<(usize, usize, usize), Graph>>,
    cg: DBuf, ch: DBuf, pub cx: DBuf, ck: DBuf, cv: DBuf,
    r: DBuf, pub x: DBuf, x2: DBuf, y: DBuf, co: DBuf, q: DBuf, k: DBuf, v: DBuf, ao: DBuf, act: DBuf, tmp: DBuf,
    lg: DBuf, sh: DBuf, dn: DBuf, dz: DBuf, di: DBuf, dv: DBuf, h: Pinned,
    /// while set: the rows that reach the output matrix are kept here (glimmer_make.rs)
    pub seen: RefCell<Option<Vec<u16>>>,
}

/// Build an unmodified NVFP4 sub-head of ASCII/code/English + special tokens from `<model_dir>/tokenizer.json` (zero requanting; 99.87% English/code coverage, 38% smaller drafter head!).
fn build_sub_head(g: &Glimmer) -> R<Option<(Lin, [DBuf; 3], Vec<u32>)>> {
    if crate::glimmer::env_usize("GLIMMER_SUBHEAD", 1) == 0 { return Ok(None); }
    let tj_path = format!("{}/tokenizer.json", g.dir);
    let Ok(txt) = std::fs::read_to_string(&tj_path) else { return Ok(None); };
    let Ok(j) = crate::json::Json::parse(&txt) else { return Ok(None); };
    let Some(vocab) = j.get("model").and_then(|m| m.get("vocab")).and_then(|v| v.as_obj()) else { return Ok(None); };
    // Include ASCII/code/English BPE tokens + English typographic punctuation (UTF-8 0xE2 0x80 .. -> byte-BPE "âĢ": — – ‘ ’ “ ” … •)
    let is_ascii_bpe = |s: &str| s.chars().all(|ch| { let o = ch as u32; o < 128 || matches!(o, 0x120 | 0x10a | 0x109 | 0x10d) });
    let is_keep_bpe = |s: &str| is_ascii_bpe(s) || s.contains("âĢ");
    let mut keep = vec![false; VOCAB];
    for (tok, idv) in vocab {
        if let Some(id) = idv.as_f64().map(|x| x as usize) {
            if id < VOCAB && is_keep_bpe(tok) { keep[id] = true; }
        }
    }
    for id in 200000..VOCAB { keep[id] = true; }
    let mut ids: Vec<u32> = (0..VOCAB).filter(|&i| keep[i]).map(|i| i as u32).collect();
    let max_sub = crate::glimmer::env_usize("GLIMMER_SUBHEAD_MAX", 0);
    if max_sub > 0 && max_sub < ids.len() {
        let mut trimmed: Vec<u32> = ids.iter().copied().filter(|&i| (i as usize) < 200000).take(max_sub.saturating_sub(VOCAB - 200000)).collect();
        trimmed.extend((200000..VOCAB).map(|i| i as u32));
        ids = trimmed;
    }
    // Pad to a multiple of 64 using lowest non-included IDs
    let target = ((ids.len() + 63) / 64) * 64;
    for i in 0..VOCAB {
        if ids.len() >= target { break; }
        if !keep[i] { ids.push(i as u32); keep[i] = true; }
    }
    let n_sub = ids.len();
    if n_sub >= VOCAB { return Ok(None); }
    let d_ids = DBuf::from_slice(&ids.iter().map(|&x| x as i32).collect::<Vec<_>>())?;
    let w_buf = DBuf::new(n_sub * (D / 2))?;
    let s_buf = DBuf::new(n_sub * (D / 16))?;
    g.l1(&g.kn.gather_fp4, n_sub, 256, &mut args![g.head.w, g.head.ws, d_ids.ptr, D as i32, n_sub as i32, w_buf.ptr, s_buf.ptr])?;
    g.s.sync()?;
    let lin = Lin { fmt: FP4, w: w_buf.ptr, ws: s_buf.ptr, g: g.head.g, n: n_sub, k: D, t: 0, rb: 0, t0: 0, lo: -1 };
    let mut lin = lin; let t = g.tk.regroup(&mut [&mut lin], false, &g.s)?.remove(0);
    Ok(Some((lin, [w_buf, s_buf, t], ids)))
}

/// Most rows that a graphed take-over holds
const TAKE: usize = 32;
fn put_items(mt: &Meta, items: &[(i32, i32, i32)], g: &Glimmer) -> R<()> {
    let c = |f: &dyn Fn(&(i32, i32, i32)) -> i32| items.iter().map(f).collect::<Vec<i32>>(); mt.put(&[(0, &c(&|i| i.0)), (1, &c(&|i| i.1)), (2, &c(&|i| i.2))], &g.s).map_err(|e| e.into())
}
impl Drafter {
    pub fn load(dir: &str, g: &Glimmer) -> R<Drafter> { Self::load_slots(dir, g, g.nslot) }
    pub fn load_slots(dir: &str, g: &Glimmer, nslot: usize) -> R<Drafter> {
        let v = View::open(Path::new(dir))?;
        let mut w = Weights::load_split(&v, &|n| !n.ends_with("input_scale") && !n.ends_with("codebook"), &|n| n.ends_with("_proj.weight") || n.ends_with("_proj.weight_scale") || n.ends_with("_projection.weight") || n == "fc.weight" || n == "fc.weight_scale", true, false)?;
        let book = |n: &str| -> R<Vec<u16>> { let b = v.bytes(n).ok_or(format!("missing {n}"))?; if b.len() != VOCAB * RANK * 2 { return Err(format!("{n}: wrong size").into()); } Ok(b.chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect()) };
        let bf = |n: &str| -> R<Lin> { let t = w.get(n).ok_or(format!("missing {n}"))?; Ok(Lin { fmt: BF16, w: t.ptr, ws: 0, g: 1.0, n: t.info.shape[0], k: t.info.shape[1], t: 0, rb: 0, t0: 0, lo: -1 }) };
        let mut layers: Vec<Layer> = vec![];
        for li in 0..NL {
            let q = |n: &str| Lin::fp4(&v, &w, &format!("layers.{li}.{n}")); let p = |n: &str| w.ptr(&format!("layers.{li}.{n}"));
            layers.push(Layer { n1: p("input_layernorm.weight"), n2: p("post_attention_layernorm.weight"), acb: p("attention_conv.base_kernel"), mcb: p("mlp_conv.base_kernel"),
                acp: bf(&format!("layers.{li}.attention_conv.kernel_projection.weight"))?, mcp: bf(&format!("layers.{li}.mlp_conv.kernel_projection.weight"))?,
                q: q("self_attn.q_proj")?, k: q("self_attn.k_proj")?, v: q("self_attn.v_proj")?, o: q("self_attn.o_proj")?, qn: p("self_attn.q_norm.weight"), kn: p("self_attn.k_norm.weight"),
                gate: q("mlp.gate_proj")?, up: q("mlp.up_proj")?, down: q("mlp.down_proj")? });
        }
        let cap = g.cap.min(16384);
        let (mut kc, mut vc) = (vec![], vec![]);
        for _ in 0..NL { for c in [&mut kc, &mut vc] { let b = DBuf::new(nslot * cap * NKV * 256)?; b.zero()?; c.push(b); } }
        let (mut fc, mut tiles) = (Lin::fp4(&v, &w, "fc")?, vec![]);
        for l in layers.iter_mut() { let Layer { q, k, v, o, gate, up, down, acp, mcp, .. } = l; for c in [acp, mcp] { tiles.push(g.tk.regroup16(&mut [c], &g.s)?); } for (set, pair) in [(vec![q, k, v], false), (vec![o], false), (vec![gate, up], true), (vec![down], false)].iter_mut() { tiles.extend(g.tk.regroup(set, *pair, &g.s)?); } }
        tiles.extend(g.tk.regroup(&mut [&mut fc], false, &g.s)?);
        let mut sel = bf("candidate_selector.hidden_projection.weight")?; let (mut sub_head, mut look) = (None, None);
        if let Some((l, [w, s, t], ids)) = build_sub_head(g)? {
            // with a first look the matrix is only read token by token, without one only in tiles
            let file = std::env::var("GLIMMER_LOOK").unwrap_or_else(|_| format!("{dir}/{}", glimmer_look::FILE)); look = Look::load(&file, g, &l, &mut sel)?;
            if look.is_none() && file != "none" { eprintln!("glimmer: no {file}; `relay glimmer-look <model> <drafter>` makes it and saves about 1.6 ms per round"); }
            if look.is_some() { tiles.extend([w, s]); } else { tiles.push(t); } sub_head = Some((l, ids));
        }
        if look.is_none() { tiles.push(g.tk.regroup16(&mut [&mut sel], &g.s)?); }
        let ahead = match &g.ahead { Some(a) if env_usize("GLIMMER_AHEAD_DRAFT", 1) != 0 => { let (mut r, mut t) = (Reads::new(), Reads::new()); t.add(&[&fc]);
            for l in &layers { r.add(&[&l.acp]); r.add(&[&l.q, &l.k, &l.v]); r.add(&[&l.o]); r.add(&[&l.mcp]); r.add(&[&l.gate]); r.add(&[&l.down]); t.add(&[&l.k, &l.v]); }
            match &look { Some(k) => { r.add(&[&sel, &k.p]); r.add(&[&k.a]); } None => { r.add(&[sub_head.as_ref().map_or(&g.head, |x| &x.0)]); r.add(&[&sel]); } } let mut b = Reads::new(); b.then(&t); b.then(&r); Some([Ahead::new(r, 0, Some(a))?, Ahead::new(t, 0, Some(a))?, Ahead::new(b, 0, Some(a))?]) } _ => None };
        w.drop_temp();
        let (b, n, mm) = (|n: usize| DBuf::new(n), DROWS, g.mmax);
        Ok(Drafter { fc, hn: w.ptr("hidden_norm.weight"), layers, norm: w.ptr("norm.weight"), sel,
            books: Books { p: book("candidate_selector.predecessor_codebook")?, c: book("candidate_selector.successor_codebook")? }, sub_head, look, _tiles: tiles, ahead, kc, vc, cap,
            ma: Meta::new(mm, 4)?, mc: Meta::new(n, 4)?, md: Meta::new(n, 12)?, graphs: RefCell::new(HashMap::new()),
            cg: b(mm * D * 10)?, ch: b(mm * D * 2)?, cx: b(mm * D * 2)?, ck: b(mm * 2048)?, cv: b(mm * 2048)?,
            r: b(n * D * 2)?, x: b(n * D * 2)?, x2: b(n * D * 2)?, y: b(n * D * 2)?, co: b(n * 1664 * 2)?, q: b(n * 8192)?, k: b(n * 2048)?, v: b(n * 2048)?, ao: b(n * 8192)?,
            act: b(n * I * 2)?, tmp: b(32 << 20)?, lg: b(n * VOCAB * 4)?, sh: b(n * RANK * 4)?, dn: b(n * 4)?, dz: b(n * 4)?, di: b(n * LIST * 4)?, dv: b(n * LIST * 4)?,
            h: Pinned::new(n * (4 + LIST * 8 + RANK * 4))?, seen: RefCell::new(None), _w: w })
    }
    fn lin(&self, g: &Glimmer, l: &Lin, x: u64, y: u64, m: usize) -> R<()> {
        g.tm(&[(l, y, false)], x, m)
    }
    fn norm(&self, g: &Glimmer, y: u64, r: u64, w: u64, x: u64, m: usize) -> R<()> {
        let z = 0u64; g.kp("norm", || g.l1(&g.kn.add_norm, m, 256, &mut args![y, z, r, z, 0f32, w, 1e-5f32, 0i32, 0i32, z, x, z, 0i32]))
    }

    /// Take over target rows as drafting context: (row of the last target pass, position, slot).
    pub fn absorb(&self, g: &Glimmer, items: &[(i32, i32, i32)]) -> R<()> {
        let n = items.len(); if n == 0 { return Ok(()); }
        if n > TAKE { put_items(&self.ma, items, g)?; return self.take(g, &self.ma, n); }
        put_items(&self.mc, items, g)?; if let Some(a) = self.helper(g, n) { a[1].go(&[])?; }
        self.take_graph(g, n)
    }
    /// the helpers, if a pass of m rows has one beside it
    fn helper(&self, g: &Glimmer, m: usize) -> Option<&[Ahead; 3]> { self.ahead.as_ref().filter(|_| m <= AROWS && !g.kprof) }
    fn take_graph(&self, g: &Glimmer, n: usize) -> R<()> { self.counted(g, n, (n, 0, 1), || self.take(g, &self.mc, n)) }
    /// a pass of m rows whose kernels count what they read
    fn counted(&self, g: &Glimmer, m: usize, key: (usize, usize, usize), f: impl Fn() -> R<()>) -> R<()> {
        g.graphed(&self.graphs, key, || { g.tk.count.set(self.helper(g, m).map_or(0, |a| a[0].counter())); let r = f(); g.tk.count.set(0); r })
    }
    fn take(&self, g: &Glimmer, mt: &Meta, n: usize) -> R<()> {
        g.l3(&g.kn.copy, (5 * D / 256, n, 1), 256, &mut args![g.cat.ptr, (5 * D) as i32, 0i32, mt.col(0), self.cg.ptr, (5 * D) as i32, 0i32, (5 * D) as i32])?;
        g.kp("fc", || self.lin(g, &self.fc, self.cg.ptr, self.ch.ptr, n))?;
        self.norm(g, 0, self.ch.ptr, self.hn, self.cx.ptr, n)?;
        for (li, l) in self.layers.iter().enumerate() {
            g.kp("kv", || g.tm(&[(&l.k, self.ck.ptr, false), (&l.v, self.cv.ptr, false)], self.cx.ptr, n))?;
            g.l3(&g.kn.prep, (1, n, 1), 256, &mut args![0u64, self.ck.ptr, self.cv.ptr, 0i32, NKV as i32, 0u64, l.kn, 1f32, g.ifr.ptr, mt.col(1), mt.col(2), self.cap as i32, self.kc[li].ptr, self.vc[li].ptr])?;
        }
        Ok(())
    }

    fn body(&self, g: &Glimmer, bs: usize, b: usize) -> R<()> {
        let (m, np, kn, mt, z) = (bs * b, bs * (b - 1), &g.kn, &self.md, 0u64);
        let (tok, pos, slot, blk) = (mt.col(0), mt.col(1), mt.col(2), mt.col(8));
        let (r, x, x2, y, bi, cap) = (self.r.ptr, self.x.ptr, self.x2.ptr, self.y.ptr, b as i32, self.cap as i32);
        let ns = Glimmer::n_split(bs, NKV);
        let conv = |x: u64, base: u64, side: i32, y: u64| g.kp("conv", || g.l3(&kn.conv, (26, m, 1), 256, &mut args![x, self.co.ptr, base, bi, side, y]));
        g.l1(&kn.embed, m, 256, &mut args![g.embed.w, g.embed.ws, g.embed.g, tok, 0i32, 0f32, r])?;
        let mut prev = z;
        for (li, l) in self.layers.iter().enumerate() {
            self.norm(g, prev, r, l.n1, x2, m)?;
            g.kp("conv weights", || self.lin(g, &l.acp, x2, self.co.ptr, m))?;
            conv(x2, l.acb, 0, x)?;
            g.kp("qkv", || g.tm(&[(&l.q, self.q.ptr, false), (&l.k, self.k.ptr, false), (&l.v, self.v.ptr, false)], x, m))?;
            g.kp("prep", || g.l3(&kn.prep, (5, m, 1), 256, &mut args![self.q.ptr, self.k.ptr, self.v.ptr, 32i32, NKV as i32, l.qn, l.kn, 1f32, g.ifr.ptr, pos, slot, cap, self.kc[li].ptr, self.vc[li].ptr]))?;
            g.kp("attention", || g.l3(&kn.attn_d, (NKV, bs, ns as usize), 128, &mut args![self.q.ptr, self.kc[li].ptr, self.vc[li].ptr, pos, blk, NKV as i32, cap, WIN as i32, self.tmp.ptr]))?;
            g.kp("red", || g.l3(&kn.red, (4, m, 1), 256, &mut args![self.tmp.ptr, ns, 32i32, z, self.ao.ptr, z, 0i32]))?;
            g.kp("o", || self.lin(g, &l.o, self.ao.ptr, x, m))?;
            conv(x, l.acb, 1, y)?;
            self.norm(g, y, r, l.n2, x2, m)?;
            g.kp("conv weights", || self.lin(g, &l.mcp, x2, self.co.ptr, m))?;
            conv(x2, l.mcb, 0, x)?;
            for a in (0..m).step_by(TROWS) { g.kp("mlp", || g.tk.mlp(&l.gate, &l.up, x + (a * D * 2) as u64, self.act.ptr + (a * I * 2) as u64, (m - a).min(TROWS), &g.s))?; }
            g.kp("down", || self.lin(g, &l.down, self.act.ptr, x, m))?;
            conv(x, l.mcb, 1, y)?;
            prev = y;
        }
        self.norm(g, prev, r, self.norm, x2, m)?;
        g.l3(&kn.copy, (D / 256, np, 1), 256, &mut args![x2, D as i32, 0i32, mt.col(3), x, D as i32, 0i32, D as i32])?;
        self.heads(g, x, np)
    }
    /// The candidates and the selector's hidden states of `np` rows at `x`
    fn heads(&self, g: &Glimmer, x: u64, np: usize) -> R<()> {
        if let Some(k) = &self.look { return k.run(g, (&self.sel, self.sh.ptr), x, np, self.lg.ptr, (WANT, LEAST, LIST), (self.dn.ptr, self.di.ptr, self.dv.ptr)); }
        let nv = if let Some((sh, _)) = &self.sub_head { g.kp("head", || g.tk.mm(&[(sh, self.lg.ptr, true)], x, np, false, &g.s))?; sh.n } else { g.head_mm(x, self.lg.ptr, np)?; VOCAB };
        g.kp("selector", || g.tk.mm(&[(&self.sel, self.sh.ptr, true)], x, np, false, &g.s))?;
        g.kp("cands", || g.l1(&g.kn.cands, np, 512, &mut args![self.lg.ptr, nv as i32, WANT as i32, LEAST as i32, LIST as i32, 1f32, 1e6f32, self.md.col(4), self.dn.ptr, self.dz.ptr, self.di.ptr, self.dv.ptr]))
    }
    /// What `heads` found, once the GPU is done: counts, places in the drafter's vocabulary, scores, hidden states
    fn fetch(&self, g: &Glimmer, np: usize) -> R<(&[i32], &[u32], &[f32], &[f32])> {
        let h = self.h.ptr; let o = [0, np * 4, np * (4 + LIST * 4), np * (4 + LIST * 8)];
        unsafe { for (o, d, n) in [(o[0], &self.dn, 4), (o[1], &self.di, LIST * 4), (o[2], &self.dv, LIST * 4), (o[3], &self.sh, RANK * 4)] { cuda::dtoh_async(h.add(o), d.ptr, np * n, &g.s)?; } }
        g.s.sync()?;
        Ok(unsafe { (std::slice::from_raw_parts(h as *const i32, np), std::slice::from_raw_parts(h.add(o[1]) as *const u32, np * LIST),
            std::slice::from_raw_parts(h.add(o[2]) as *const f32, np * LIST), std::slice::from_raw_parts(h.add(o[3]) as *const f32, np * RANK)) })
    }
    /// The drafter's vocabulary, where it has an output matrix of its own
    pub fn sub_ids(&self) -> Option<&[u32]> { self.sub_head.as_ref().map(|x| x.1.as_slice()) }
    /// The candidates of any rows [..][D]: places in the drafter's vocabulary and scores
    pub fn lists(&self, g: &Glimmer, x: &[u16]) -> R<Vec<(Vec<u32>, Vec<f32>)>> {
        let mut o = vec![];
        for c in x.chunks(TROWS * D) { let np = c.len() / D; g.s.sync()?; self.x.upload(c)?; self.md.put(&[(4, &vec![1f32.to_bits() as i32; np])], &g.s)?; self.heads(g, self.x.ptr, np)?; let (cn, id, va, _) = self.fetch(g, np)?;
            for r in 0..np { let n = (cn[r].max(0) as usize).min(LIST); o.push((id[r * LIST..r * LIST + n].to_vec(), va[r * LIST..r * LIST + n].to_vec())); } }
        Ok(o)
    }

    /// Take over `rows` (see absorb), then draft `b - 1` positions after each request's pending token. One helper reads ahead for both: one that started
    /// for the draft while the kernels of the take-over still fill the GPU would get its blocks wherever there is room, several to an SM, and stay there.
    pub fn draft(&self, g: &Glimmer, rows: &[(i32, i32, i32)], reqs: &[Req], b: usize) -> R<Vec<Block>> {
        let (bs, m, np) = (reqs.len(), reqs.len() * b, reqs.len() * (b - 1));
        if bs == 0 || !(2..=16).contains(&b) || m > DROWS { return Err("drafter: bad batch".into()); }
        let (mut t, mut p, mut sl, mut ix, mut blk) = (vec![MASK; m], vec![0; m], vec![0; m], vec![], vec![]);
        for (i, r) in reqs.iter().enumerate() {
            t[i * b] = r.tok as i32;
            for j in 0..b { p[i * b + j] = (r.pos + j) as i32; sl[i * b + j] = r.slot as i32; if j > 0 { ix.push((i * b + j) as i32); } }
            blk.extend([(i * b) as i32, b as i32, r.slot as i32, (r.pos + b) as i32]);
        }
        self.md.put(&[(0, &t), (1, &p), (2, &sl), (3, &ix), (4, &vec![1f32.to_bits() as i32; np]), (8, &blk)], &g.s)?;
        let a = self.helper(g, m);
        if rows.is_empty() || rows.len() > TAKE || a.is_none() { if !rows.is_empty() { self.absorb(g, rows)?; if a.is_some() { g.s.sync()?; } } if let Some(a) = a { a[0].go(&[])?; } }
        else { put_items(&self.mc, rows, g)?; a.unwrap()[2].go(&[])?; self.take_graph(g, rows.len())?; }
        self.counted(g, m, (bs, b, 0), || self.body(g, bs, b))?;
        let (cn, id, va, sh) = self.fetch(g, np)?; if let Some(v) = self.seen.borrow_mut().as_mut() { v.extend(self.x.download::<u16>(np * D)?); }
        let remap = self.sub_ids();
        Ok((0..bs).map(|i| { let mut k = Block::default();
            for r in i * (b - 1)..(i + 1) * (b - 1) {
                let n = cn[r] as usize; if n < LEAST || n > LIST { break; }
                let mut c: Vec<(f32, u32)> = (0..n).map(|j| {
                    let raw_id = id[r * LIST + j];
                    (va[r * LIST + j], remap.map_or(raw_id, |m| m[raw_id as usize]))
                }).collect();
                c.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                k.ids.push(c.iter().map(|x| x.1).collect()); k.un.push(c.iter().map(|x| x.0).collect()); k.h.extend_from_slice(&sh[r * RANK..(r + 1) * RANK]);
            } k }).collect())
    }
    pub fn copy_prefix(&self, g: &Glimmer, from: usize, to: usize) -> R<()> {
        let n = self.cap * NKV * 256;
        for c in self.kc.iter().chain(&self.vc) { cuda::copy_d2d(c.ptr + (to * n) as u64, c.ptr + (from * n) as u64, n, &g.s)?; }
        Ok(())
    }
}

/// `glimmer-draftpass <model> <drafter> <context>`: time of taking over 5 rows, of a draft and of both in a row, then kernel by kernel (each waited for)
pub fn cli_draftpass(dir: &str, draft: &str, ctx: usize) -> R<()> {
    let _d = cuda::Device::open(0)?; let mut g = Glimmer::load(dir, 1, (ctx + 256).max(4096), 1024)?; let d = Drafter::load(draft, &g)?; g.drop_originals();
    let tok = |i: usize| (i * 7919 % 199000) as u32; let mut p = 0;
    while p < ctx { let n = (ctx - p).min(1024); let rows: Vec<crate::glimmer::Row> = (0..n).map(|i| crate::glimmer::Row { slot: 0, tok: tok(p + i), pos: p + i }).collect(); g.forward(&rows, &[])?; d.absorb(&g, &(0..n).map(|i| (i as i32, (p + i) as i32, 0)).collect::<Vec<_>>())?; g.s.sync()?; p += n; }
    let rq = [Req { slot: 0, pos: ctx, tok: 1234 }]; let it: Vec<_> = (0..5).map(|i| (i as i32, (ctx + i as usize) as i32, 0)).collect();
    let time = |f: &dyn Fn() -> R<()>| -> R<f64> { let mut t = vec![]; for _ in 0..21 { g.s.sync()?; let t0 = std::time::Instant::now(); f()?; g.s.sync()?; t.push(t0.elapsed().as_secs_f64() * 1e3); } t.sort_by(|a, b| a.total_cmp(b)); Ok(t[10]) };
    println!("take over 5 rows {:.2} ms, draft {:.2} ms, both {:.2} ms (context {ctx})", time(&|| d.absorb(&g, &it))?, time(&|| d.draft(&g, &[], &rq, 16).map(|_| ()))?, time(&|| d.draft(&g, &it, &rq, 16).map(|_| ()))?);
    g.kprof = true; for (nm, a) in [("draft", false), ("take over", true)] { g.kms.borrow_mut().clear(); for _ in 0..5 { if a { d.absorb(&g, &it)?; } else { d.draft(&g, &[], &rq, 16)?; } g.s.sync()?; }
        let mut v: Vec<_> = g.kms.borrow().iter().map(|(k, x)| (*k, x.0 / 5.0, x.1 / 5)).collect(); v.sort_by(|a, b| b.1.total_cmp(&a.1)); println!("{nm}: {:.2} ms in all", v.iter().map(|x| x.1).sum::<f64>()); for (k, x, c) in v { println!("    {k:22} {x:7.2} ms  x{c}  {:6.1} us each", x * 1e3 / c as f64); } }
    Ok(())
}
