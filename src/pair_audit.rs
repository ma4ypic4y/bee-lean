//! The judge of the programs, in the audit build only.
//!
//! In a correct file the types of every argument and its domain are equal, so a program that tests too little is right
//! there by luck, and asking the plain rules at each "yes" shows nothing. Here every program is also asked about pairs
//! of spines that do not belong together: the function of one check with the argument of another one of the same key, a
//! domain with the type of an argument from somewhere else, and spines in which one subterm was changed at random
//! (`judge_tweak`). `audit_fuzz` makes pairs of patterns of its own, for rules the file's pairs do not try. Each "yes",
//! crossed or not, is judged by building both types with plain substitution (`subst.rs`; the variables of the context
//! are opaque cells) and comparing them node by node. That is what a yes means (`pair.rs`): the same term, but for
//! proof positions and for levels that are equal for all values.
use super::code::*;
use super::dom::{doms, CONTEXT, LEVEL, LITERAL};
use crate::heap::*;
use crate::info::inf;
use crate::kernel::*;

/// One question: f, and x: the argument's node; for a variable its number, with the entry of its domain in `doms`.
#[derive(Clone, Copy, PartialEq)]
pub struct Ask {
    pub f: u32,
    pub x: u32,
    pub dom: u32,
}
#[derive(Default)]
pub struct Cross {
    seen: IdMap<u64, (u32, Vec<Ask>)>,
    last: Vec<(u64, Ask)>, // questions of any key
    pub consts: Vec<u32>,  // nodes of visible constants
    pub fuzzed: u64,
    pub fuzzed_yes: u64,
    pub twisted: u64,
    pub twisted_yes: u64,
    pub tweaked: u64,
    pub tweaked_yes: u64,
    pub mixed: u64,
    pub mixed_yes: u64,
    pub judged: u64,
    pub alone: u64, // a yes of the machine code that the plain code did not give a pass before
    pub crossed: u64,
    pub crossed_yes: u64,
    pub more: u64,
    pub more_yes: u64,
    pub moved: u64,
    pub moved_yes: u64,
    pub placed: u64,
    pub both: u64,
    pub mlast: Vec<(u32, u32, u32, u32)>,
}
static mut CROSS: Option<Cross> = None;
/// A question of `audit_run` is asked: both ways to run its program are compared, whoever's declaration it is.
pub static mut TWINS: bool = false;
pub fn cross() -> &'static mut Cross {
    unsafe { (*std::ptr::addr_of_mut!(CROSS)).get_or_insert_with(Cross::default) }
}
/// Spines kept for a key, and how many checks of a key are crossed before only every 64th is.
const KEEP: usize = 4;
const ALL: u32 = 40;

impl Kernel {
    /// `LKE_AUDIT_PART=i/n`: this run asks about every n-th key only, and makes its own share of the pairs at random; n
    /// runs together ask all.
    pub(super) fn audit_mine(&self, key: u64) -> bool {
        let (i, n, ..) = self.en.part;
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as u32 % n == i
    }
    pub(super) fn audit_ask(&mut self, key: u64, q: Ask, yes: bool) {
        if !self.audit_mine(key) {
            return;
        }
        if yes {
            self.audit_judge(key, q)
        }
        let e = cross().seen.entry(key).or_default();
        e.0 += 1;
        if e.0 > ALL && e.0 % 64 != 0 {
            return;
        }
        let old = e.1.clone();
        // the domain with types from elsewhere
        let last = cross().last.clone();
        for &(k2, o) in last.iter() {
            let (k3, c) = (key >> 32 << 32 | k2 & 0xffff_ffff, Ask { f: q.f, ..o });
            cross().mixed += 1;
            if self.audit_run(k3, c) {
                cross().mixed_yes += 1;
                self.audit_judge(k3, c)
            }
        }
        if last.len() < 6 {
            cross().last.push((key, q))
        } else {
            let i = (self.judge_dice() % 6) as usize;
            cross().last[i] = (key, q)
        }
        // near misses
        for i in 0..8 {
            let ctx = key as u32 & 3 == CONTEXT;
            let mut c = q;
            if ctx && i % 4 == 1 {
                c.x += 1
            } else if ctx && i % 4 == 3 {
                c.x = c.x.saturating_sub(1)
            } else if i % 2 == 0 || ctx || key as u32 & 3 != 0 {
                c.f = self.judge_tweak_arg(q.f)
            } else {
                c.x = self.judge_tweak_arg(q.x)
            }
            if c == q {
                continue;
            }
            cross().tweaked += 1;
            if self.audit_run(key, c) {
                cross().tweaked_yes += 1;
                self.audit_judge(key, c)
            }
        }
        for o in &old {
            for c in [Ask { f: q.f, ..*o }, Ask { f: o.f, ..q }] {
                if c == q || c == *o {
                    continue;
                }
                cross().crossed += 1;
                if self.audit_run(key, c) {
                    cross().crossed_yes += 1;
                    self.audit_judge(key, c)
                }
            }
        }
        let v = &mut cross().seen.get_mut(&key).unwrap().1;
        if !v.contains(&q) {
            if v.len() >= KEEP {
                v.remove(0);
            }
            v.push(q)
        }
    }
    /// The declaration belongs to another part, and the machine code alone has gone through its nodes, as in the normal
    /// build. The keys are shared out by themselves: this part asks here, too, about each check whose key is its own,
    /// right and wrong ones, as `pair_block_plain` does.
    pub(super) fn pair_block_others(&mut self, first: u32, last: u32) {
        for n in ids(first, last) {
            let r = nd(n);
            // the machine code met pairs without a program here, as in the normal build; what it calls clean the plain
            // code must call so, too
            if r.flags & F_CLEAN != 0 {
                unsafe { (*rec(n)).flags &= !F_CLEAN }
                self.pair_node(n);
                if nd(n).flags & F_CLEAN == 0 {
                    limit(&format!("AUDIT: pair: node {n} is clean by the machine code alone"))
                }
            }
            if r.tag != APP || r.c == 0 {
                continue;
            }
            let x = nd(r.b);
            let b = match x.tag {
                APP | CONST if x.c != 0 => x.c,
                SORT => LEVEL,
                NAT | STR | BYTES => LITERAL,
                _ if r.flags & F_ARG != 0 => {
                    limit(&format!("AUDIT: pair: node {n} is settled, and the type of its argument is not at hand"))
                }
                _ => continue,
            };
            let key = (nd(nd(r.a).c).a as u64) << 32 | b as u64;
            if b & 3 == 0 && !self.audit_mine(key) {
                continue;
            }
            // a yes of the machine code alone: see `pair_block`
            if !self.settle_node(r) && r.flags & F_ARG != 0 {
                cross().alone += 1;
                self.audit_judge(key, Ask { f: r.a, x: r.b, dom: 0 })
            }
        }
    }
    pub(super) fn audit_run(&mut self, key: u64, c: Ask) -> bool {
        unsafe {
            if key as u32 & 3 == CONTEXT {
                TWINS = true;
                let yes = self.one_sided::<false>(c.f, (key >> 32) as u32, doms().doms[c.dom as usize][2], c.x + 1);
                TWINS = false;
                yes
            } else {
                settle::<false>(self, key, c.f, c.x, std::ptr::null())
            }
        }
    }
    pub(super) fn audit_judge(&mut self, key: u64, q: Ask) {
        cross().judged += 1;
        let (a, mode) = ((key >> 32) as u32, key as u32 & 3);
        let a = self.audit_under(a, q.f);
        let b = match mode {
            0 => self.audit_under(key as u32, q.x),
            LEVEL => {
                let l = self.audit_succ(q.x);
                self.mk_sort(l)
            }
            LITERAL => {
                let n = match nd(q.x).tag {
                    NAT => self.pre.nat,
                    STR => self.pre.string,
                    _ => self.pre.byte_array,
                };
                self.mk_const(n, 0)
            }
            _ => self.judge_opaque(doms().doms[q.dom as usize][2], q.x + 1),
        };
        let (a, b) = if mode == CONTEXT { (self.audit_peel(a), self.audit_peel(b)) } else { (a, b) };
        if !self.judge_same(a, b) {
            limit(&format!(
                "AUDIT: pair: a program said yes to different terms: key {key:x} f {} x {} dom {}: {} and {}",
                q.f,
                q.x,
                q.dom,
                self.judge_show(a, 6),
                self.judge_show(b, 6)
            ));
        }
    }
    fn audit_succ(&mut self, x: u32) -> LevelId {
        self.lv.mk(crate::level::LNode::Succ(nd(x).a))
    }
    /// The node t of the head constant's type under the arguments and levels of the spine n.
    fn audit_under(&mut self, t: u32, n: u32) -> u32 {
        let (h, args) = self.spine(n);
        let args: Vec<u32> = args.iter().map(|&x| self.judge_opaque(x, 0)).collect();
        let ps = self.lv.params(inf(nd(h).a).up).to_vec();
        let t = self.inst_levels(t, &ps, nd(h).b);
        self.instantiate_rev(t, &args)
    }

    // --------------------------------------------------------------------------------------------- pairs made at
    // random
    /// Take a term t of the file. A and B are t with some subterms and levels replaced by variables and parameters,
    /// each in its own way; the spines hold what was taken out. So the types are equal, and mostly the program says so.
    /// Then patterns and spines are changed in one place and asked again. All that is made here are nodes of the
    /// engine: the programs and the shapes are thrown away at the end.
    pub fn audit_fuzz(&mut self, last: u32) {
        let rounds = std::env::var("LKE_FUZZ").ok().and_then(|s| s.parse().ok()).unwrap_or(30_000u32);
        if cross().consts.len() < 50 {
            return;
        }
        let sizes = doms().sizes();
        let (i, n, ..) = self.en.part;
        if n > 1 {
            self.judge_seed(i)
        }
        for _ in 0..rounds / n {
            let t = id_of(1 + self.judge_dice() % (number_of(last) - 1));
            if !matches!(nd(t).tag, APP | PI | LAM | LET | PROJ | SORT | CONST) || self.audit_size(t, 80) >= 80 {
                continue;
            }
            let pick = |k: &mut Kernel| {
                let i = k.judge_dice() as usize % cross().consts.len();
                cross().consts[i]
            };
            let (hf, hx) = (pick(self), pick(self));
            let mut fs = vec![];
            let a = self.audit_abstract(t, 0, hf, &mut fs);
            // the last argument is variable 0
            fs.reverse();
            let f = self.mk_apps(hf, &fs);
            let ctx = self.judge_dice() % 3 == 0 && (nd(t).mask & 1 == 0 && nd(t).flags & F_WIDE == 0);
            let (key, q, b, xs);
            if ctx {
                b = self.judge_lower(t, 0);
                xs = vec![];
                let i = doms().add_dom(b);
                if doms().doms[i as usize][0] == 0 {
                    continue;
                }
                key = (a as u64) << 32 | doms().doms[i as usize][0] as u64;
                q = Ask { f, x: 0, dom: i };
            } else {
                let mut v = vec![];
                b = self.audit_abstract(t, 0, hx, &mut v);
                v.reverse();
                let x = self.mk_apps(hx, &v);
                xs = v;
                key = (a as u64) << 32 | b as u64;
                q = Ask { f, x, dom: 0 };
            }
            cross().fuzzed += 1;
            if self.audit_run(key, q) {
                cross().fuzzed_yes += 1;
                self.audit_judge(key, q)
            }
            for _ in 0..8 {
                let (mut key, mut q) = (key, q);
                match self.judge_dice() % 4 {
                    0 => {
                        let a =
                            if self.judge_dice() % 3 == 0 { self.judge_tweak_var(a) } else { self.judge_tweak(a, 0) };
                        if nd(a).extent() as usize > fs.len() {
                            continue;
                        }
                        key = (a as u64) << 32 | key as u32 as u64
                    }
                    1 if !ctx => {
                        let b =
                            if self.judge_dice() % 3 == 0 { self.judge_tweak_var(b) } else { self.judge_tweak(b, 0) };
                        if nd(b).extent() as usize > xs.len() {
                            continue;
                        }
                        key = key >> 32 << 32 | b as u64
                    }
                    1 => {
                        let b =
                            if self.judge_dice() % 3 == 0 { self.judge_tweak_var(b) } else { self.judge_tweak(b, 0) };
                        let i = doms().add_dom(b);
                        if doms().doms[i as usize][0] == 0 {
                            continue;
                        }
                        q.dom = i;
                        key = key >> 32 << 32 | doms().doms[i as usize][0] as u64;
                    }
                    2 => q.f = self.judge_tweak_arg(f),
                    _ if !ctx => q.x = self.judge_tweak_arg(q.x),
                    _ => q.x = 1 + self.judge_dice() % 2,
                }
                cross().twisted += 1;
                if self.audit_run(key, q) {
                    cross().twisted_yes += 1;
                    self.audit_judge(key, q)
                }
            }
        }
        forget();
        super::one::forget_one();
        doms().cut(sizes);
    }
    fn audit_size(&self, n: u32, max: u32) -> u32 {
        let r = nd(n);
        let kid = |m: u32, left: u32| if left == 0 { 0 } else { self.audit_size(m, left) };
        let mut s = 1;
        let ks: &[u32] = match r.tag {
            APP | LAM | PI => &[r.a, r.b],
            LET => &[r.a, r.b, r.c],
            PROJ => &[r.c],
            _ => &[],
        };
        for &k in ks {
            if s >= max {
                return s;
            }
            s += kid(k, max - s)
        }
        s
    }
    /// n, d binders inside, with variables of the context and here and there a subterm replaced by variables that stand
    /// for the new entries of `out`, and levels that the head h has replaced by its parameters.
    fn audit_abstract(&mut self, n: u32, d: u32, h: u32, out: &mut Vec<u32>) -> u32 {
        let r = *nd(n);
        let z = self.judge_dice();
        // nothing below names one of the d binders
        let free = d == 0 || r.flags & F_WIDE == 0 && d < 64 && r.mask & ((1 << d) - 1) == 0;
        if r.tag == BVAR && r.a >= d || free && out.len() < 20 && z % 7 == 0 {
            let x = (0..d).fold(n, |x, _| self.judge_lower(x, 0));
            let i = out.iter().position(|&y| y == x && z >> 8 & 3 != 0).unwrap_or(out.len());
            if i == out.len() {
                out.push(x)
            }
            return self.mk_bvar(d + i as u32);
        }
        let ps = self.lv.params(inf(nd(h).a).up).to_vec();
        let ls = self.lv.list(nd(h).b).to_vec();
        let mut level = |k: &mut Kernel, l: u32| {
            if k.judge_dice() % 4 == 0 && !k.lv.has_param(l) {
                return l;
            }
            if let crate::level::LNode::Succ(m) = k.lv.get(l) {
                if let Some(i) = ls.iter().position(|&x| x == m) {
                    let p = k.lv.mk(crate::level::LNode::Param(ps[i]));
                    return k.lv.mk(crate::level::LNode::Succ(p));
                }
            }
            match ls.iter().position(|&x| x == l) {
                Some(i) => k.lv.mk(crate::level::LNode::Param(ps[i])),
                None => 0,
            }
        };
        match r.tag {
            APP => {
                let a = self.audit_abstract(r.a, d, h, out);
                let b = self.audit_abstract(r.b, d, h, out);
                self.mk_app(a, b)
            }
            LAM => {
                let a = self.audit_abstract(r.a, d, h, out);
                let b = self.audit_abstract(r.b, d + 1, h, out);
                self.mk_lam(a, b)
            }
            PI => {
                let a = self.audit_abstract(r.a, d, h, out);
                let b = self.audit_abstract(r.b, d + 1, h, out);
                self.mk_pi(a, b)
            }
            LET => {
                let a = self.audit_abstract(r.a, d, h, out);
                let b = self.audit_abstract(r.b, d, h, out);
                let c = self.audit_abstract(r.c, d + 1, h, out);
                self.mk_let(a, b, c)
            }
            PROJ => {
                let c = self.audit_abstract(r.c, d, h, out);
                self.mk_proj(r.a, r.b, c)
            }
            SORT => {
                let l = level(self, r.a);
                self.mk_sort(l)
            }
            CONST if r.b != 0 => {
                let v: Vec<u32> = self.lv.list(r.b).to_vec().iter().map(|&l| level(self, l)).collect();
                let l = self.lv.mk_list(&v);
                self.mk_const(r.a, l)
            }
            _ => n,
        }
    }
}
