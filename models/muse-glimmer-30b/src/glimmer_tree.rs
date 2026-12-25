//! Draft trees for Muse Glimmer: which tokens go into the next verify pass. Candidates come from the drafter's block (DFlash 2: likely tokens for each of
//! the next 15 positions, and its selector, which scores a token given the one before), from earlier places in the text that look like its end, and from
//! what the target itself expected in the last passes: most of their rows were branches it did not take, but what it expected there is a good guide to
//! what comes on the branch it took instead. A log-linear score and two small networks turn what is known about a candidate - the drafter's score, the
//! request's own sampling noise, what followed the same words before, the target's earlier expectations - into the chance that the target picks it. The
//! tree holds the nodes the target is likeliest to reach. Nothing here can change the output: the target checks every token.
use crate::glimmer_net::{dot16, dots, exps, largest, lns, wide, Fast, Net, RANK};
use std::collections::{BinaryHeap, VecDeque};

const NONE: u32 = u32::MAX;

/// One drafted block: per position the likeliest tokens with their logits (best first), and the selector's projected hidden state.
#[derive(Default)]
pub struct Block { pub ids: Vec<Vec<u32>>, pub un: Vec<Vec<f32>>, pub h: Vec<f32> }
/// The selector's two tables (bf16): a token as predecessor and as successor.
pub struct Books { pub p: Vec<u16>, pub c: Vec<u16> }
/// One node of a draft tree: its token, parent node (-1: the pending token), depth from 0, and the estimated chance that the target gets here.
#[derive(Clone, Debug)]
pub struct Node { pub tok: u32, pub up: i32, pub depth: usize, pub p: f32 }

/// The text of one request, indexed by the last token and by the last three.
pub struct Past { t: Vec<u32>, h1: Vec<u32>, p1: Vec<u32>, h3: Vec<u32>, p3: Vec<u32> }
/// Something that followed a similar place before: the token, how many tokens before it agree, and how often it followed the last token lately.
#[derive(Clone, Copy)]
pub struct Seen { pub tok: u32, pub m: u32, pub n: u32, pub n3: u32, pub at: u32 }
impl Past {
    pub fn new(vocab: usize) -> Past { Past { t: vec![], h1: vec![NONE; vocab], p1: vec![], h3: vec![NONE; 1 << 16], p3: vec![] } }
    fn key(&self, i: usize) -> usize { ((self.t[i].wrapping_mul(0x9e3779b1) ^ self.t[i - 1].wrapping_mul(0x85ebca77) ^ self.t[i - 2].wrapping_mul(0xc2b2ae3d)).wrapping_mul(0x27d4eb2f) >> 16) as usize }
    pub fn len(&self) -> usize { self.t.len() }
    pub fn push(&mut self, t: u32) {
        let i = self.t.len(); self.t.push(t); self.p1.push(std::mem::replace(&mut self.h1[t as usize], i as u32));
        let p = if i < 2 { NONE } else { let k = self.key(i); std::mem::replace(&mut self.h3[k], i as u32) }; self.p3.push(p);
    }
    /// Forget everything from token `n` on.
    pub fn cut(&mut self, n: usize) {
        while self.t.len() > n {
            let i = self.t.len() - 1; self.h1[self.t[i] as usize] = self.p1[i]; if i >= 2 { let k = self.key(i); self.h3[k] = self.p3[i]; }
            self.t.pop(); self.p1.pop(); self.p3.pop();
        }
    }
    /// Make the index hold the prompt `t`, keeping what it shares with the text before.
    pub fn restart(&mut self, t: &[u32]) { let n = self.t.iter().zip(t).take_while(|(a, b)| a == b).count(); self.cut(n); for &x in &t[n..] { self.push(x); } }
    pub fn has(&self, t: u32) -> bool { self.h1[t as usize] != NONE }
    /// What followed earlier places that end like `tail` (at least its last token), the longest agreement first.
    fn find(&self, tail: &[u32], out: &mut Vec<Seen>) {
        out.clear(); let n = self.t.len(); let v = tail[tail.len() - 1];
        let add = |q: usize, count: u32, out: &mut Vec<Seen>| {
            let mut m = 0; while m < tail.len() && m <= q && self.t[q - m] == tail[tail.len() - 1 - m] { m += 1; }
            if m == 0 { return; }
            let c = self.t[q + 1]; match out.iter_mut().find(|x| x.tok == c) { Some(x) => { x.m = x.m.max(m as u32); x.n += count; x.n3 += (m > 2) as u32; } None => out.push(Seen { tok: c, m: m as u32, n: count, n3: (m > 2) as u32, at: q as u32 }) } };
        let (mut q, mut left) = (self.h1[v as usize], 64); let mut low = n as u32;
        while q != NONE && left > 0 { if (q as usize) + 1 < n { add(q as usize, 1, out); left -= 1; } low = q; q = self.p1[q as usize]; }
        if q != NONE && tail.len() >= 3 {                    // a common token: older places by their last three tokens
            let l = tail.len(); let k = ((tail[l - 1].wrapping_mul(0x9e3779b1) ^ tail[l - 2].wrapping_mul(0x85ebca77) ^ tail[l - 3].wrapping_mul(0xc2b2ae3d)).wrapping_mul(0x27d4eb2f) >> 16) as usize;
            let (mut q, mut left) = (self.h3[k], 48); while q != NONE && left > 0 { if q < low { add(q as usize, 0, out); } left -= 1; q = self.p3[q as usize]; }
        }
        if let Some(b) = (0..out.len()).max_by(|&i, &j| out[i].m.cmp(&out[j].m).then(j.cmp(&i))) { out.swap(0, b); }
    }
}

/// Tokens kept per row of a verify pass, passes kept, and rows used as hints for one place.
pub const SAID: usize = 16;
pub const PASSES: usize = 8;
pub const NV: usize = 3;
/// What the target expected after one row of a pass: its likeliest tokens (best first) and their log-chances, the last one standing for every token that
/// is not listed; and the share of the tokens before each.
#[derive(Clone, Copy)]
pub struct Told { pub ids: [u32; SAID], pub l: [f32; SAID + 1], pub cum: [f32; SAID + 1] }
impl Told {
    pub fn new(ids: [u32; SAID], x: [f32; SAID]) -> Told {
        let (mut l, mut cum) = ([0f32; SAID + 1], [1f32; SAID + 1]); l[..SAID].copy_from_slice(&x); l[SAID] = (x[SAID - 1] - 1.0).clamp(-14.0, -5.0);
        let mut e = x; exps(&mut e); let mut z = 0.0; for i in 0..SAID { cum[i] = z; z += e[i]; } Told { ids, l, cum }
    }
    /// Is the token in place j worth a look: one of those that make up 95 %, or not far below them?
    fn counts(&self, j: usize) -> bool { self.cum[j] < 0.95 || self.l[j] > -7.0 }
}
/// The rows of one verify pass: the token a row read, the row before it (-1: the text), its place in the text, and what the target expected next.
#[derive(Default)]
pub struct Pass { tok: Vec<u32>, up: Vec<i32>, pos: Vec<u32>, told: Vec<Told> }
impl Pass { pub fn row(&mut self, tok: u32, up: i32, pos: usize, t: Told) { self.tok.push(tok); self.up.push(up); self.pos.push(pos as u32); self.told.push(t); } }
/// A row that tells something about a place: a = how many tokens before the two places agree, d = their distance in the text, age = passes since.
#[derive(Clone, Copy)]
struct Hint { a: u32, d: u32, age: u32, row: usize }
/// The last passes of one request, the newest first.
#[derive(Default)]
pub struct Said { p: VecDeque<Pass> }
impl Said {
    pub fn clear(&mut self) { self.p.clear(); }
    pub fn add(&mut self, p: Pass) { self.p.truncate(PASSES - 1); self.p.push_front(p); }
    /// For the place after `tail`, whose last token stands at `pos`: the row that read the same token after the longest agreement (then the nearest, then the
    /// newest), the best row at the same place that read another token, and the second best of the first kind.
    fn find(&self, past: &Past, tail: &[u32], pos: usize) -> [Option<Hint>; NV] {
        let (mut a, mut b, mut a2): (Option<Hint>, Option<Hint>, Option<Hint>) = (None, None, None); let (n, last) = (tail.len(), tail[tail.len() - 1]);
        let key = |h: &Hint| (h.a, std::cmp::Reverse(h.d), std::cmp::Reverse(h.age)); let over = |h: &Hint, x: &Option<Hint>| x.as_ref().map_or(true, |x| key(h) > key(x));
        for (age, p) in self.p.iter().enumerate() { for (row, (&tok, &at)) in p.tok.iter().zip(&p.pos).enumerate() {
            let same = tok == last; if !same && at as usize != pos { continue; }
            // back along the branch, then along the text before the pass
            let (mut m, mut q, mut i) = (same as u32, p.up[row], p.pos[0] as usize);
            for j in 1..n.min(16) { let x = if q >= 0 { let x = p.tok[q as usize]; q = p.up[q as usize]; x } else { if i == 0 { break; } i -= 1; past.t[i] }; if x != tail[n - 1 - j] { break; } m += 1; }
            let h = Hint { a: m, d: (at as i64 - pos as i64).unsigned_abs() as u32, age: age as u32, row };
            if same { if over(&h, &a) { a2 = a; a = Some(h); } else if over(&h, &a2) { a2 = Some(h); } } else if b.map_or(true, |x| h.a > x.a) { b = Some(h); }
        } }
        [a, b, a2]
    }
}
/// One hint at a place, with what it says. `top`: the best sum of log-chance and noise among the tokens that make up 95 %.
#[derive(Clone, Copy)]
pub struct View { pub has: bool, pub a: u32, pub d: u32, pub age: u32, pub top: f32, pub t: Told }

/// Lengths of agreement that count as one class; class 0: never seen here.
pub const NB: usize = 10;
fn bin(m: u32) -> usize { match m { 0..=4 => m as usize, 5..=6 => 5, 7..=9 => 6, 10..=15 => 7, 16..=31 => 8, _ => 9 } }
/// Weight groups: one per depth 0..7, then 8-9, 10-14, and everything past the drafter's block.
pub const NG: usize = 11;
pub fn group(k: usize, drafted: bool) -> usize { if !drafted { 10 } else { match k { 0..=7 => k, 8..=9 => 8, _ => 9 } } }
/// How the path to a node went. `at[j]`: the chance that the text now stands at position j of the drafter's block (a token the drafter did not
/// foresee, or one it expected and that never came, shifts everything after it); `gap`: how far the last token was below the drafter's best;
/// `sum`: the log-chance of the whole path under the drafter; `low`: its largest gap.
#[derive(Clone, Copy)]
pub struct Trail { pub at: [f32; SPAN], pub gap: f32, pub sum: f32, pub low: f32 }
pub const SPAN: usize = 18;
/// Chances of an extra token, of a missing one, and of a token out of nowhere.
pub const EXTRA: f32 = 0.06; pub const MISS: f32 = 0.06; pub const ANY: f32 = 1e-3;
impl Default for Trail { fn default() -> Trail { let mut at = [0.0; SPAN]; at[0] = 1.0; Trail { at, gap: 0.0, sum: 0.0, low: 0.0 } } }
/// What is known about one candidate.
#[derive(Clone, Copy, Default)]
pub struct Cand { pub al: f32, pub l: f32, pub u: f32, pub g: f32, pub seen: f32, pub pair: f32, pub tri: f32, pub age: f32, pub m: u8, pub best: bool, pub listed: bool }
/// What is the same for all candidates of a place: weight group, 16th best and best log-chance, best sum of log-chance and noise, longest agreement class.
#[derive(Clone, Copy, Default)]
pub struct Place { pub g: usize, pub l16: f32, pub l1: f32, pub top: f32, pub m: u8 }

/// The log-linear score. Weights: l, g, seen, pair, not listed, [agreement class], [class if longest], al; then for "something else": constant, 16th best
/// log-chance, best one.
pub const NF: usize = 6 + 2 * NB + 3;
pub fn score(w: &[f32; NF], c: &Cand) -> f32 {
    w[0] * c.l + w[1] * c.g + w[2] * c.seen + w[3] * c.pair + if c.listed { 0.0 } else { w[4] } + w[5 + c.m as usize] + if c.best { w[5 + NB + c.m as usize] } else { 0.0 } + w[5 + 2 * NB] * c.al
}
pub fn other(w: &[f32; NF], p: &Place) -> f32 { w[NF - 3] + w[NF - 2] * p.l16 + w[NF - 1] * p.l1 }
/// Candidates further than this below the best are left at their linear score.
pub const NEAR: f32 = 6.0;

/// Inputs of the first network, which corrects the score: F1 numbers per candidate, then the ones that are mostly 0, then what the place is like.
pub const F1: usize = 8;
const R1: usize = F1 + NB + 7;
pub const I1: usize = R1 + 3 + NG + 4;
pub fn dense1(c: &Cand, p: &Place) -> [f32; F1] { let s = c.l + c.g - p.top; [c.l * 0.2, c.g * 0.3, s.max(-3.0) * 0.5, c.l.max(-3.0) * 0.4, (c.g - 2.0).max(0.0) * 0.4, c.u * 0.2, c.al * 0.2, (c.al - c.l).clamp(-6.0, 6.0) * 0.3] }
#[inline(always)] pub fn rest1(c: &Cand, mut on: impl FnMut(usize, f32)) {
    on(F1 + c.m as usize, 1.0); let k = F1 + NB; if c.seen > 0.0 { on(k, 1.0); } if !c.listed { on(k + 1, 1.0); }
    if c.m > 0 { on(k + 2, c.pair); on(k + 3, c.tri); on(k + 4, c.age); if c.best { on(k + 5, 1.0); on(k + 6, c.tri); } }
}
pub fn place1(p: &Place, tr: &Trail, mut on: impl FnMut(usize, f32)) {
    on(R1, p.l1 * 0.5); on(R1 + 1, p.l16 * 0.2); on(R1 + 2, p.top * 0.3); on(R1 + 3 + p.g, 1.0);
    let k = R1 + 3 + NG; on(k, tr.at[p.g.min(8)]); on(k + 1, tr.gap.min(8.0) * 0.3); on(k + 2, tr.sum.max(-20.0) * 0.1); on(k + 3, tr.low.min(8.0) * 0.2);
}
/// Its terms for "something else"
pub fn terms1(p: &Place) -> [f32; 4] { [1.0, p.l1, p.l16, p.m as f32 * 0.2] }

/// Inputs of the second network, which adds what the hints say: per candidate its score `s` below the best, log-chance and noise, and for each hint the
/// target's log-chance there, whether it was listed, how it compares with the best there (noise included), whether it is one of the 95 %, and the first.
pub const F2: usize = 3 + 6 * NV;
pub const I2: usize = F2 + 7 * NV + 4;
#[inline(always)] pub fn dense2(s: f32, c: &Cand, v: &[View; NV], at: &[u8; NV]) -> [f32; F2] {
    let mut x = [0f32; F2]; x[0] = s.max(-10.0) * 0.2; x[1] = c.l.max(-12.0) * 0.2; x[2] = c.g * 0.3;
    for ((v, &j), y) in v.iter().zip(at).zip(x[3..].chunks_exact_mut(6)) { if !v.has { continue; } let j = (j as usize).min(SAID); let (l, q) = (v.t.l[j], v.t.cum[j] < 0.95); let e = l + c.g - v.top;
        y[0] = l.max(-12.0) * 0.2; y[1] = (j < SAID) as u32 as f32; y[2] = e.max(-10.0) * 0.3; y[3] = e.max(-2.0) * 0.5; y[4] = q as u32 as f32; y[5] = (q && e > -1e-4) as u32 as f32; }
    x
}
pub fn place2(k: usize, v: &[View; NV], mut on: impl FnMut(usize, f32)) {
    for (i, v) in v.iter().enumerate() { if !v.has { continue; } let y = F2 + 7 * i; on(y, 1.0); on(y + 1, v.t.l[0].exp()); on(y + 2 + match v.a + (i == 1) as u32 { 0 | 1 => 0, 2 => 1, 3 | 4 => 2, _ => 3 }, 1.0); if (if i == 1 { v.age } else { v.d }) == 0 { on(y + 6, 1.0); } }
    let y = F2 + 7 * NV; if v[0].has && (1..=2).contains(&v[0].d) { on(y, 1.0); } if v[0].has && v[0].age == 0 { on(y + 1, 1.0); } if k == 0 { on(y + 2, 1.0); } if (1..=3).contains(&k) { on(y + 3, 1.0); }
}
pub const T2: usize = 2 + 2 * NV;
pub fn terms2(v: &[View; NV]) -> [f32; T2] { let mut o = [0.0; T2]; o[0] = 1.0; if v[0].has { o[1] = v[0].a.min(6) as f32 * 0.2; } for (i, v) in v.iter().enumerate() { if v.has { o[2 + 2 * i] = 1.0; o[3 + 2 * i] = v.t.l[0].exp(); } } o }

/// Units of the two networks
pub const H1: usize = 24; pub const P1: usize = 16; pub const H2: usize = 28; pub const P2: usize = 16;
/// All that is fitted (glimmer_tree_weights.rs): the score, and both networks with the weights of their terms for "something else".
#[derive(Clone)]
pub struct Weights { pub w: [[f32; NF]; NG], pub n1: Net<I1, H1, P1>, pub o1: [[f32; 4]; NG], pub n2: Net<I2, H2, P2>, pub o2: [f32; T2] }
/// The same, laid out for speed.
pub struct Chooser { w: [[f32; NF]; NG], n1: Fast<I1, F1, H1, { H1 / 4 }, P1, { P1 / 4 }>, o1: [[f32; 4]; NG], n2: Fast<I2, F2, H2, { H2 / 4 }, P2, { P2 / 4 }>, o2: [f32; T2] }
impl Chooser { pub fn new(w: &Weights) -> Chooser { Chooser { w: w.w, n1: Fast::new(&w.n1), o1: w.o1, n2: Fast::new(&w.n2), o2: w.o2 } } }

#[derive(Default)]
struct Depth { emb: Vec<f32>, g: Vec<f32>, seen: Vec<f32>, map: Vec<u16>, pr: Vec<f32>, cross: Vec<Vec<f32>> }
/// Working memory for one tree. After `look`: the candidates of a place (tok, c), the hints (v), and per candidate where each hint lists it (SAID: nowhere)
/// and whether one of them makes it worth a look whatever its score.
#[derive(Default)]
pub struct Work { d: Vec<Depth>, ev: Vec<Seen>, s: Vec<f32>, e: Vec<f32>, al: Vec<f32>, g: Vec<f32>, tail: Vec<u32>, pub tok: Vec<u32>, pub c: Vec<Cand>, pub v: Views, pub at: Vec<([u8; NV], bool)> }
pub struct Views(pub [View; NV]);
impl Default for Views { fn default() -> Views { Views([View { has: false, a: 0, d: 0, age: 0, top: 0.0, t: Told { ids: [NONE; SAID], l: [0.0; SAID + 1], cum: [1.0; SAID + 1] } }; NV]) } }
/// `noise(k, tokens, out)` appends the sampling noise of tokens for the place k after the pending token, times the temperature (0 for greedy decoding).
pub struct Ask<'a> { pub block: &'a Block, pub books: &'a Books, pub past: &'a Past, pub said: &'a Said, pub noise: &'a dyn Fn(usize, &[u32], &mut Vec<f32>) }
fn slot(map: &[u16], ids: &[u32], t: u32) -> usize { let mut i = (t.wrapping_mul(0x9e3779b1) >> 22) as usize; while map[i] != u16::MAX && ids[map[i] as usize] != t { i = (i + 1) & 1023; } i }
/// Asks the cache for one row of a table.
#[inline(always)] fn fetch(r: &[u16]) {
    #[cfg(target_arch = "aarch64")] for i in (0..r.len()).step_by(32) { unsafe { std::arch::asm!("prfm pldl1keep, [{}]", in(reg) r.as_ptr().add(i), options(nostack, preserves_flags, readonly)) } }
    #[cfg(not(target_arch = "aarch64"))] let _ = r;
}
fn row(t: &[u16], i: u32) -> &[u16] { &t[i as usize * RANK..(i as usize + 1) * RANK] }

impl Work {
    pub fn start(&mut self, blocks: usize) { self.d.clear(); self.d.resize_with(blocks, Depth::default); }
    /// Position j of the block: a table of its tokens and their chances without regard to the path.
    fn table(&mut self, a: &Ask, j: usize) {
        let d = &mut self.d[j]; if !d.pr.is_empty() { return; } let (ids, un) = (&a.block.ids[j], &a.block.un[j]);
        d.map.resize(1024, u16::MAX); for (i, &t) in ids.iter().enumerate() { let q = slot(&d.map, ids, t); d.map[q] = i as u16; }
        d.pr.extend(un.iter().map(|x| x - un[0])); let z = exps(&mut d.pr); for x in d.pr.iter_mut() { *x /= z; }
    }
    /// For the tokens of position k: their chances at position j.
    fn cross(&mut self, a: &Ask, k: usize, j: usize) {
        if self.d[k].cross.is_empty() { self.d[k].cross.resize(a.block.ids.len(), vec![]); } if !self.d[k].cross[j].is_empty() { return; }
        let v = if j == k { self.d[k].pr.clone() } else { a.block.ids[k].iter().map(|&t| self.chance(a, j, t)).collect() }; self.d[k].cross[j] = v;
    }
    fn chance(&self, a: &Ask, j: usize, t: u32) -> f32 { if j >= self.d.len() { return 0.0; } let d = &self.d[j]; let i = d.map[slot(&d.map, &a.block.ids[j], t)]; if i == u16::MAX { 0.0 } else { d.pr[i as usize] } }
    /// The trail after one more token `t`, whose score was `l` where the best was `l1`.
    pub fn step(&mut self, a: &Ask, tr: &Trail, t: u32, l: f32, l1: f32) -> Trail {
        let mut n = Trail { at: [0.0; SPAN], gap: l1 - l, sum: tr.sum + l, low: tr.low.max(l1 - l) }; let nb = a.block.ids.len();
        for j in 0..nb.min(SPAN - 2) { let w = tr.at[j]; if w < 1e-4 { continue; } for i in j..(j + 2).min(nb) { self.table(a, i); }
            n.at[j + 1] += w * (1.0 - EXTRA - MISS) * (self.chance(a, j, t) + ANY); n.at[j] += w * EXTRA * ANY; n.at[j + 2] += w * MISS * (self.chance(a, j + 1, t) + ANY); }
        let z: f32 = n.at.iter().sum(); if z > 0.0 { for x in n.at.iter_mut() { *x /= z; } } n
    }
    /// The candidates after `tail`, whose last token stands k - 1 places after the pending one, with everything known about them.
    pub fn look(&mut self, a: &Ask, k: usize, tail: &[u32], tr: &Trail) -> Place {
        self.tok.clear(); self.c.clear(); self.at.clear(); for v in self.v.0.iter_mut() { v.has = false; }
        a.past.find(tail, &mut self.ev); let total: f32 = self.ev.iter().map(|x| x.n).sum::<u32>() as f32 + 1.0;
        let (t3, now) = (self.ev.iter().map(|x| x.n3).sum::<u32>() as f32 + 0.5, a.past.len() as f32); let age = |e: &Seen| 1.0 / (1.0 + (now - e.at as f32) * 0.002);
        let nb = a.block.ids.len(); let mut p = Place { g: group(k, k < nb), m: self.ev.iter().map(|e| bin(e.m) as u8).max().unwrap_or(0), ..Place::default() };
        if k >= nb {
            for (i, e) in self.ev.iter().enumerate() { if e.m >= 4 || i == 0 { self.tok.push(e.tok); self.c.push(Cand { seen: 1.0, pair: e.n as f32 / total, tri: e.n3 as f32 / t3, age: age(e), m: bin(e.m) as u8, best: i == 0, ..Cand::default() }); } }
            self.g.clear(); (a.noise)(k, &self.tok, &mut self.g); for (c, g) in self.c.iter_mut().zip(&self.g) { c.g = *g; } return p;
        }
        self.table(a, k); let mut mix = [0f32; SPAN]; for j in 0..nb.min(SPAN - 1) { let w = tr.at[j]; if w > 1e-3 { mix[j] += w * (1.0 - MISS); mix[j + 1] += w * MISS; } }
        for j in 0..nb { if mix[j] > 1e-3 { self.table(a, j); self.cross(a, k, j); } }
        let (ids, un, d) = (&a.block.ids[k], &a.block.un[k], &mut self.d[k]); let n = ids.len();
        if d.emb.is_empty() {
            for &t in ids { fetch(row(&a.books.c, t)); } (a.noise)(k, ids, &mut d.g); d.seen.extend(ids.iter().map(|&t| a.past.has(t) as u32 as f32));
            d.emb.resize(n * RANK, 0.0); for (x, &t) in d.emb.chunks_exact_mut(RANK).zip(ids) { for (x, &y) in x.iter_mut().zip(row(&a.books.c, t)) { *x = wide(y); } }
        }
        // the drafter's scores given the last token of `tail`, and their logarithmic chances
        let mut ah = [0f32; RANK]; for ((x, &p), &y) in ah.iter_mut().zip(row(&a.books.p, tail[tail.len() - 1])).zip(&a.block.h[k * RANK..(k + 1) * RANK]) { *x = wide(p) * y; }
        self.s.clear(); self.s.resize(n, 0.0); dots(&d.emb, &ah, &mut self.s); for (x, u) in self.s.iter_mut().zip(un) { *x += u; }
        let mx = largest(&self.s); self.e.clear(); self.e.extend(self.s.iter().map(|x| x - mx)); let z = mx + exps(&mut self.e).ln();
        self.e.clear(); self.e.extend_from_slice(&self.s); let (_, x, _) = self.e.select_nth_unstable_by(n.min(16) - 1, |a, b| b.total_cmp(a)); (p.l16, p.l1) = (*x - z, mx - z);
        self.tok.extend_from_slice(ids); for j in 0..n { self.c.push(Cand { l: self.s[j] - z, u: un[j] - un[0], g: d.g[j], seen: d.seen[j], listed: true, ..Cand::default() }); }
        self.at.resize(n, ([SAID as u8; NV], false));
        // tokens that the drafter's list lacks join it: the ones that followed the same words before, and the ones the target expected at a similar place
        let low = un[n - 1] - z; let join = |t: u32, c: &mut Vec<Cand>, tok: &mut Vec<u32>, at: &mut Vec<([u8; NV], bool)>| {
            let j = d.map[slot(&d.map, ids, t)]; if j != u16::MAX { return j as usize; } if let Some(j) = tok[n..].iter().position(|&x| x == t) { return n + j; }
            tok.push(t); at.push(([SAID as u8; NV], false)); c.push(Cand { l: low + dot16(&ah, row(&a.books.c, t)), u: un[n - 1] - un[0], seen: a.past.has(t) as u32 as f32, ..Cand::default() }); c.len() - 1 };
        for e in &self.ev { fetch(row(&a.books.c, e.tok)); }
        for (i, e) in self.ev.iter().enumerate() { let j = join(e.tok, &mut self.c, &mut self.tok, &mut self.at); let c = &mut self.c[j]; c.m = bin(e.m) as u8; c.pair = e.n as f32 / total; c.tri = e.n3 as f32 / t3; c.age = age(e); c.best = i == 0; }
        let mut on = [[0u16; SAID]; NV];
        for (q, h) in a.said.find(a.past, tail, a.past.len() - 1 + k).into_iter().enumerate() { let Some(h) = h else { continue }; let t = a.said.p[h.age as usize].told[h.row];
            for (j, &x) in t.ids.iter().enumerate() { if x == NONE { break; } let worth = t.counts(j);
                let i = if worth { join(x, &mut self.c, &mut self.tok, &mut self.at) } else { let i = d.map[slot(&d.map, ids, x)]; if i != u16::MAX { i as usize } else if let Some(i) = self.tok[n..].iter().position(|&y| y == x) { n + i } else { continue } };
                self.at[i].0[q] = j as u8; self.at[i].1 |= worth; on[q][j] = i as u16; }
            self.v.0[q] = View { has: true, a: h.a, d: h.d, age: h.age, top: f32::MIN, t };
        }
        if self.c.len() > n { self.g.clear(); (a.noise)(k, &self.tok[n..], &mut self.g); for (c, g) in self.c[n..].iter_mut().zip(&self.g) { c.g = *g; } }
        for (v, on) in self.v.0.iter_mut().zip(&on) { if v.has { for j in 0..SAID { if v.t.cum[j] < 0.95 && v.t.ids[j] != NONE { v.top = v.top.max(v.t.l[j] + self.c[on[j] as usize].g); } } } }
        // the drafter's chances with its block shifted by a token that it missed or that never came
        self.al.clear(); self.al.resize(self.c.len(), 1e-5);
        for j in 0..nb { if mix[j] > 1e-3 { let w = mix[j]; for (x, y) in self.al.iter_mut().zip(&self.d[k].cross[j]) { *x += w * y; } for i in n..self.c.len() { self.al[i] += w * self.chance(a, j, self.tok[i]); } } }
        lns(&mut self.al); for (c, x) in self.c.iter_mut().zip(&self.al) { c.al = *x; } p.top = self.c.iter().map(|c| c.l + c.g).fold(f32::MIN, f32::max); p
    }
    /// `look`, and then the chance of each candidate (self.s); what is missing to 1 is the chance of any other token.
    fn chances(&mut self, a: &Ask, w: &Chooser, k: usize, tail: &[u32], tr: &Trail) -> Place {
        let p = self.look(a, k, tail, tr); let g = &w.w[p.g]; let mut o = other(g, &p); self.s.clear(); self.s.extend(self.c.iter().map(|c| score(g, c))); let best = |s: &[f32], o: f32| s.iter().cloned().fold(o, f32::max); let mut mx = best(&self.s, o);
        if k < a.block.ids.len() {
            let mut h0 = w.n1.a0; place1(&p, tr, |k, x| w.n1.add(&mut h0, k, x));
            for (s, c) in self.s.iter_mut().zip(&self.c) { if *s > mx - NEAR { let mut h = h0; rest1(c, |k, x| w.n1.add(&mut h, k, x)); *s += w.n1.run(&h, &dense1(c, &p)); } }
            o += terms1(&p).iter().zip(&w.o1[p.g]).map(|(a, b)| a * b).sum::<f32>(); mx = best(&self.s, o); let v = &self.v.0;
            if v.iter().any(|v| v.has) {
                let mut h0 = w.n2.a0; place2(k, v, |k, x| w.n2.add(&mut h0, k, x));
                for ((s, c), at) in self.s.iter_mut().zip(&self.c).zip(&self.at) { let x = *s - mx; if x > -NEAR || at.1 { *s = mx + x.max(-NEAR) + w.n2.run(&h0, &dense2(x, c, v, &at.0)); } }
                o += terms2(v).iter().zip(&w.o2).map(|(a, b)| a * b).sum::<f32>(); mx = best(&self.s, o);
            }
        }
        for x in self.s.iter_mut() { *x -= mx; } let z = (o - mx).exp() + exps(&mut self.s); for x in self.s.iter_mut() { *x /= z; } p
    }
}

struct Open { p: f32, seq: u32, up: i32, depth: usize, tok: u32, l: f32, gap: f32 }
impl PartialEq for Open { fn eq(&self, o: &Open) -> bool { self.cmp(o).is_eq() } } impl Eq for Open {}
impl PartialOrd for Open { fn partial_cmp(&self, o: &Open) -> Option<std::cmp::Ordering> { Some(self.cmp(o)) } }
impl Ord for Open { fn cmp(&self, o: &Open) -> std::cmp::Ordering { self.p.total_cmp(&o.p).then(o.seq.cmp(&self.seq)) } }

/// The `n` likeliest nodes, likeliest first (a parent always comes before its children). Nodes less likely than `floor` or `deep` levels down are left out.
pub fn build(a: &Ask, w: &Chooser, k: &mut Work, n: usize, floor: f32, deep: usize) -> Vec<Node> {
    let mut out: Vec<Node> = Vec::with_capacity(n); let mut open: BinaryHeap<Open> = BinaryHeap::new(); let mut seq = 0; let mut trails: Vec<Trail> = Vec::with_capacity(n);
    k.start(a.block.ids.len()); let root = a.past.len(); let keep = root.min(48); let mut tail = std::mem::take(&mut k.tail);
    // the children of node `up` (l: its log-chance under the drafter, l1: the best one there)
    let mut grow = |open: &mut BinaryHeap<Open>, out: &[Node], up: i32, depth: usize, p: f32, l: f32, l1: f32| {
        let tr = if up < 0 { Trail::default() } else { let q = &out[up as usize]; let t = if q.up < 0 { Trail::default() } else { trails[q.up as usize] }; let t = if depth < deep { k.step(a, &t, q.tok, l, l1) } else { t }; trails.push(t); t };
        if depth >= deep { return; }
        tail.clear(); tail.extend_from_slice(&a.past.t[root - keep..]); tail.resize(keep + depth, 0); let mut x = up; while x >= 0 { let y = &out[x as usize]; tail[keep + y.depth] = y.tok; x = y.up; }
        let l1 = k.chances(a, w, depth, &tail, &tr).l1;
        for ((x, &tok), c) in k.s.iter().zip(&k.tok).zip(&k.c) { let q = p * x; if q >= floor { seq += 1; open.push(Open { p: q, seq, up, depth, tok, l: c.l, gap: l1 }); } }
    };
    grow(&mut open, &out, -1, 0, 1.0, 0.0, 0.0);
    while out.len() < n { let Some(x) = open.pop() else { break }; out.push(Node { tok: x.tok, up: x.up, depth: x.depth, p: x.p }); if out.len() < n { grow(&mut open, &out, out.len() as i32 - 1, x.depth + 1, x.p, x.l, x.gap); } }
    drop(grow); k.tail = tail; out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn past_follows_the_text() {
        let t = [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 9, 9, 7, 2, 3, 4]; let mut p = Past::new(100); for x in t { p.push(x); }
        let mut o = vec![]; p.find(&[7, 2, 3, 4], &mut o);
        assert_eq!((o[0].tok, o[0].m, o[0].n), (9, 3, 1)); assert!(o.iter().any(|x| x.tok == 5 && x.m == 3));
        // going back to a shared beginning leaves no trace of what came after
        let mut q = Past::new(100); for x in &t[..8] { q.push(*x); } p.restart(&t[..8]);
        assert_eq!(p.t, q.t); assert_eq!(p.h1, q.h1); assert_eq!(p.h3, q.h3); assert_eq!(p.p1, q.p1); assert_eq!(p.p3, q.p3); assert!(!p.has(9));
    }
    /// the target was all but sure of `x` there
    fn sure(x: u32) -> Told { Told::new(std::array::from_fn(|i| if i == 0 { x } else { 100 + i as u32 }), std::array::from_fn(|i| if i == 0 { -0.02 } else { -4.0 - i as f32 })) }
    /// the text 1 2 3 and a pass over it with the branches 4 5 and 6 5
    fn example() -> (Past, Said) {
        let mut p = Past::new(200); for x in [1, 2, 3] { p.push(x); } let mut a = Pass::default(); for (tok, up, pos, x) in [(3, -1, 2, 50), (4, 0, 3, 51), (5, 1, 4, 52), (6, 0, 3, 53), (5, 3, 4, 54)] { a.row(tok, up, pos, sure(x)); }
        let mut s = Said::default(); s.add(a); (p, s)
    }
    #[test]
    fn hints_come_from_the_rows_that_agree() {
        let (p, mut s) = example(); let what = |s: &Said, tail: &[u32]| s.find(&p, tail, tail.len() - 1).map(|h| h.map(|h| (s.p[h.age as usize].told[h.row].ids[0], h.a, h.d, h.age)));
        assert_eq!(what(&s, &[1, 2, 3, 6, 5]), [Some((54, 5, 0, 0)), None, Some((52, 1, 0, 0))]);       // the whole branch agrees; the other 5 only by itself
        assert_eq!(what(&s, &[1, 2, 3, 7]), [None, Some((51, 3, 0, 0)), None]);                        // nobody read a 7, but this place was looked at
        assert_eq!(what(&s, &[1, 2, 3, 7, 9, 5]), [Some((52, 1, 1, 0)), None, Some((54, 1, 1, 0))]);     // the same token one place on
        for _ in 0..PASSES { assert!(what(&s, &[1, 2, 3, 6, 5])[0].is_some()); s.add(Pass::default()); } assert!(what(&s, &[1, 2, 3, 6, 5])[0].is_none());
        let t = sure(9); assert!(t.counts(0) && !t.counts(4) && t.cum[0] == 0.0 && (t.cum[1] - 0.98).abs() < 1e-3 && t.cum[SAID] == 1.0);
    }
    #[test]
    fn trees_hold_what_the_target_expected() {
        let (p, s) = example(); let bk = Books { p: vec![0; 200 * RANK], c: vec![0; 200 * RANK] }; let b = Block { ids: vec![vec![10, 11, 12], vec![20, 21, 22]], un: vec![vec![2.0, 1.5, 1.0]; 2], h: vec![0.5; 2 * RANK] }; let c = Chooser::new(&crate::glimmer_tree_weights::W);
        let none = Said::default(); let quiet = |_: usize, t: &[u32], o: &mut Vec<f32>| o.resize(o.len() + t.len(), 0.0); let mut k = Work::default();
        for (said, hit) in [(&s, true), (&none, false)] { let a = Ask { block: &b, books: &bk, past: &p, said, noise: &quiet };
            k.start(2); let q = k.chances(&a, &c, 0, &[1, 2, 3], &Trail::default()); let z: f32 = k.s.iter().sum(); assert!(z > 0.0 && z < 1.0 + 1e-5 && q.l1 < 0.0); assert_eq!(k.tok.len(), k.c.len()); assert_eq!(k.tok.len(), k.at.len());
            assert_eq!(k.tok.iter().position(|&t| t == 50).map(|i| (k.at[i], k.c[i].listed)), hit.then_some((([0, SAID as u8, SAID as u8], true), false)));       // the drafter does not list 50, the target's last pass does
            let t = build(&a, &c, &mut k, 12, 1e-4, 8); assert_eq!(t[0].tok == 50, hit); assert!(t.windows(2).all(|w| w[0].p >= w[1].p)); assert!(t.iter().enumerate().all(|(i, n)| n.up < i as i32 && n.depth == if n.up < 0 { 0 } else { t[n.up as usize].depth + 1 }));
            assert!(build(&a, &c, &mut k, 40, 0.0, 1).iter().all(|n| n.depth == 0)); }
    }
}
