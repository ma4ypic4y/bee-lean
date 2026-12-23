//! The judge of the walk's own comparison (`walk_eq`) and of `core`, in the audit build only.
//!
//! In a correct file nearly every question is true, so a comparison that says yes too easily is right there by luck.
//! Here it is asked about pairs it never meets. A term t of the file, whose loose variables are the context's, is
//! written as a closure at random (`rep`): subterms move into slots, which are closures again; levels become parameters
//! of a substitution; beta redexes and `let`s are put in; variables of the context become slots, nodes read in the
//! context, or the engine's cells. Two such closures of one t are equal. Then t, a slot, or the substitution of one
//! side is changed in one place (`twist`), and most pairs are not.
//!
//! Each yes is judged by what a yes means: both closures are built as terms by plain substitution (`build`), brought to
//! beta-let normal form (`nf`) and compared node by node (`alike`), but for proof positions and levels that are equal
//! for all values. No code is shared with `walk_eq`. What the judge cannot settle in FUEL steps is counted, not
//! believed.
use super::cl;
use super::walk_eq::{place, w};
use crate::clo::*;
use crate::heap::*;
use crate::info::inf;
use crate::kernel::*;
use crate::level::LNode;

/// Steps of one judgement.
const FUEL: u32 = 30_000;
/// So many comparisons get questions each, then one in `LKE_WALK_JUDGE` (32 when that is not set), and one in 64 of
/// those when the file has more than 400,000 nodes.
const ALL: u64 = 100;
const KINDS: [&str; 7] = [
    "same term",
    "term changed",
    "slot or levels changed",
    "the file's pair changed",
    "core",
    "one node in many places",
    "kept for the run",
];

#[derive(Default)]
struct Judge {
    rng: u64,
    roots: u64,
    calls: u64,
    each: u64,
    asked: [u64; 7],
    yes: [u64; 7],
    kept: Vec<[u64; 2]>, // some of the pairs in `seen`
    made: Vec<[u64; 2]>, // pairs of the judge's own nodes in `seen`; gone before the nodes are
    unjudged: u64,
    missed: [u64; 2], // no, though the terms are equal; of so many looked at
}
static mut JUDGE: Option<Judge> = None;
fn j() -> &'static mut Judge {
    unsafe { (*std::ptr::addr_of_mut!(JUDGE)).get_or_insert_with(Judge::default) }
}
fn dice(n: u32) -> u32 {
    let r = &mut j().rng;
    *r = r.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
    ((*r >> 33) % n as u64) as u32
}
/// A closure in the making.
struct Rep {
    out: Vec<[u32; 2]>, // variable i of the environment
    s: u32,             // its substitution, with parameters and values
    ps: Vec<NameId>,
    ls: Vec<LevelId>,
    bad: bool, // a level that the substitution would change
    deep: u32,
}

impl Kernel {
    /// Questions made from the comparison of x and y, closures of the present context.
    pub(super) fn audit_walk(&mut self, x: Cl, y: Cl) {
        if self.audit_skip() {
            return;
        }
        let c = j();
        c.calls += 1;
        for i in 0..w().nf {
            let key = w().found[i];
            if w().seen[place(&key)] != key {
                continue;
            }
            if c.kept.len() < 256 {
                c.kept.push(key)
            } else if dice(4) == 0 {
                c.kept[dice(256) as usize] = key
            }
        }
        if c.each == 0 {
            c.each = std::env::var("LKE_WALK_JUDGE").ok().and_then(|s| s.parse().ok()).unwrap_or(32).max(1)
        }
        if c.calls > ALL && c.calls % (if self.ex.filed() > 400_000 { c.each * 64 } else { c.each }) != 0
            || self.ex.filed() < 60
        {
            return;
        }
        let m = self.mark();
        w().end = u32::MAX;
        for _ in 0..if j().each == 1 { 12 } else { 3 } {
            self.audit_release(m);
            let (t, len) = (id_of(1 + dice(self.ex.filed() as u32 - 1)), self.cl.chain.len() as u32);
            // half the time a term that is about this context
            let t = if dice(2) == 0 && x.n != 0 && self.ex.loose(x.n) <= len { x.n } else { t };
            if self.ex.loose(t) > len || nd(t).tag == BVAR || size(t, 250) >= 250 {
                continue;
            }
            let (a, b) = (self.rep(t, 0), self.rep(t, 0));
            self.audit_pair(0, a, b);
            let c = self.core(a);
            j().asked[4] += 1;
            if c != a {
                j().yes[4] += 1;
                self.audit_yes(4, c, a)
            }
            for _ in 0..3 {
                let v = self.twist(t, 0, len);
                if self.ex.loose(v) > len {
                    continue;
                }
                let c = self.rep(v, 0);
                self.audit_pair(1, a, c);
                self.audit_pair(1, c, b);
            }
            self.audit_places(t);
            if dice(4) == 0 {
                self.audit_wide(t)
            }
            for p in [a, b] {
                let Some(q) = self.twist_env(p) else { continue };
                self.audit_pair(2, p, q);
                self.audit_pair(2, a, q);
            }
            self.audit_seen();
        }
        for (p, q) in [(x, y), (y, x)] {
            self.audit_release(m);
            if p.n == 0 || size(p.n, 400) >= 400 {
                continue;
            }
            let n = env(p.e).len;
            let v = self.twist(p.n, 0, n);
            if self.ex.loose(v) <= n {
                self.audit_pair(3, cl(v, p.e), q);
                self.audit_pair(3, p, cl(v, p.e));
            }
            if let Some(p) = self.twist_env(p) {
                self.audit_pair(3, p, q)
            }
            self.audit_seen();
        }
        self.audit_release(m);
        w().end = E0;
    }
    /// The judge's nodes go, and before them every pair of theirs that is kept.
    fn audit_release(&mut self, m: (u32, u32)) {
        for key in j().made.drain(..) {
            let s = &mut w().seen[place(&key)];
            if *s == key {
                *s = [0; 2]
            }
        }
        self.release(m);
    }
    /// Pairs of file nodes that are kept as equal for the whole run, asked again where they were not met: at other
    /// places of the context, one side moved by one, a slot changed, other levels.
    fn audit_seen(&mut self) {
        for _ in 0..4 {
            // of the file's pairs or of those just made
            let from = if dice(3) == 0 || j().made.is_empty() { &j().kept } else { &j().made };
            if from.is_empty() {
                return;
            }
            let [a, s] = from[dice(from.len() as u32) as usize];
            let (n, m) = (a as u32, (a >> 32) as u32);
            let (r, q) = (nd(n), nd(m));
            let p = r.extent().max(q.extent()) + dice(5);
            let low = |r: &Rec| if r.mask == 0 { 0 } else { r.mask.trailing_zeros() };
            // variable i lies at place b - i
            let mut env = |k: &mut Kernel, r: &Rec, b: u32, ls: u32| {
                let (e, off) = k.cl.new_env(r.extent(), ls);
                for i in 0..r.extent() {
                    *slot(off + r.extent() - 1 - i) = [0, b - i]
                }
                e
            };
            let (ls, lt) = (s as u32, (s >> 32) as u32);
            let x = cl(n, env(self, r, p + low(r), ls));
            let y = cl(m, env(self, q, p + low(q), lt));
            self.audit_pair(6, x, y);
            let z = cl(m, env(self, q, p + low(q) + 1, lt));
            self.audit_pair(6, x, z);
            if ls | lt != 0 {
                let z = cl(m, env(self, q, p + low(q), if dice(2) == 0 { ls } else { 0 }));
                self.audit_pair(6, x, z);
            }
            // one slot changed: another place, or a closed term
            let (e, r, other) = if dice(2) == 0 { (x, r, y) } else { (y, q, x) };
            if r.range > 0 {
                let (f, off) = self.cl.new_env(r.extent(), crate::clo::env(e.e).ls);
                for i in 0..r.extent() {
                    *slot(off + i) = *slot(crate::clo::env(e.e).off + i)
                }
                let mut i = dice(r.extent());
                if dice(3) != 0 {
                    i = low(r)
                }
                let c = id_of(1 + dice(self.ex.filed() as u32 - 1));
                let v = slot(off + r.extent() - 1 - i);
                *v = if dice(2) == 0 && nd(c).range == 0 && nd(c).tag != BVAR { [c, 0] } else { [0, v[1] + 1] };
                self.audit_pair(6, cl(e.n, f), other);
                // and in both, where it is the same variable
                let g = cl(e.n, f);
                self.audit_pair(6, g, g);
            }
        }
    }
    /// Spines `c x y z` whose arguments are functions with one of a few bodies, each body read in the context under a
    /// binder or, through a slot, beside it: one node in many environments and under different numbers of binders.
    fn audit_places(&mut self, t: u32) {
        let (len, here) = (self.cl.chain.len() as u32, self.cl.here());
        let up = self.lift(t, 0, 1);
        let bodies = [t, if self.ex.loose(up) <= len { up } else { t }, self.twist(t, 0, len)];
        if self.ex.loose(bodies[2]) > len {
            return;
        }
        let (s, v) = (self.mk_sort(0), self.mk_bvar(1));
        let through = self.mk_lam(s, v);
        let mut items = vec![];
        for b in bodies {
            let f = self.mk_lam(s, b);
            items.push([f, here]);
            // twice: the same thing under two numbers
            for _ in 0..2 {
                let (e, off) = self.cl.new_env(1, 0);
                *slot(off) = [b, here];
                items.push([through, e]);
            }
        }
        let mut n = 0;
        for _ in 0..50 {
            let o = nd(id_of(1 + dice(self.ex.filed() as u32 - 1)));
            if o.tag == CONST && o.b == 0 {
                n = self.mk_const(o.a, 0);
                break;
            }
        }
        if n == 0 {
            return;
        }
        for i in 0..3 {
            let v = self.mk_bvar(i);
            n = self.mk_app(n, v)
        }
        for _ in 0..4 {
            let (e, off) = self.cl.new_env(3, 0);
            let (f, off2) = self.cl.new_env(3, 0);
            for i in 0..3 {
                *slot(off + i) = items[dice(9) as usize];
                *slot(off2 + i) = if dice(3) == 0 { items[dice(9) as usize] } else { *slot(off + i) };
            }
            // mostly the pair that is equal in another way
            let i = dice(3);
            let (x, y) = [(3, 1), (1, 3), (1, 2), (7, 8)][dice(4) as usize];
            if dice(2) == 0 {
                (*slot(off + i), *slot(off2 + i)) = (items[x], items[y])
            }
            self.audit_pair(5, cl(n, e), cl(n, f));
        }
    }
    /// t moved up until it reads variables that `Rec::mask` has no bits for, in an environment of variables of the
    /// context: against itself with the highest slot changed; and against the term with its two lowest variables
    /// exchanged, where they are exchanged in the environment, too.
    fn audit_wide(&mut self, t: u32) {
        if self.ex.loose(t) == 0 {
            return;
        }
        let by = 60 + dice(6);
        let a = self.lift(t, 0, by);
        let (u, v) = (self.mk_bvar(0), self.mk_bvar(1));
        let up = self.lift(t, 2, 2);
        let b = self.instantiate_rev(up, &[u, v]);
        let b = self.lift(b, 0, by);
        let n = self.ex.loose(a).max(self.ex.loose(b)).max(by + 2);
        let (e, off) = self.cl.new_env(n, 0);
        let (f, off2) = self.cl.new_env(n, 0);
        let (g, off3) = self.cl.new_env(n, 0);
        for i in 0..n {
            *slot(off + i) = [0, dice(n) + 1];
            *slot(off2 + i) = *slot(off + i);
            *slot(off3 + i) = *slot(off + i)
        }
        let at = |off: u32, i: u32| slot(off + n - 1 - i);
        at(off2, self.ex.loose(a) - 1)[1] += 1;
        self.audit_pair(2, cl(a, e), cl(a, f));
        (*at(off3, by), *at(off3, by + 1)) = (*at(off, by + 1), *at(off, by));
        self.audit_pair(5, cl(a, e), cl(b, g));
        self.audit_seen();
    }
    /// After each root; printed when their number is a power of two or a multiple of 32768.
    pub(super) fn audit_report(&self) {
        let j = j();
        j.roots += 1;
        if j.roots < 512 || j.roots % 32768 != 0 && !j.roots.is_power_of_two() {
            return;
        }
        eprintln!("audit: walk_eq: {} roots, {} comparisons; asked {:?} yes {:?} of {KINDS:?}; not judged {}; no to equal terms: {} of {}",
            j.roots, j.calls, j.asked, j.yes, j.unjudged, j.missed[0], j.missed[1]);
    }
    fn audit_pair(&mut self, kind: usize, a: Cl, b: Cl) {
        w().remember = [0, 3, 64][dice(3) as usize];
        j().asked[kind] += 1;
        if self.walk_eq(a, b) {
            j().yes[kind] += 1;
            for key in &w().found[..w().nf] {
                if (key[0] as u32).max((key[0] >> 32) as u32) >= E0 && w().seen[place(key)] == *key {
                    j().made.push(*key)
                }
            }
            self.audit_yes(kind, a, b);
        } else if dice(8) == 0 {
            j().missed[1] += 1;
            if self.audit_equal(a, b) == Some(true) {
                j().missed[0] += 1
            }
        }
    }
    fn audit_yes(&mut self, kind: usize, a: Cl, b: Cl) {
        match self.audit_equal(a, b) {
            Some(true) => {}
            None => j().unjudged += 1,
            Some(false) => {
                let mut fuel = FUEL;
                let (p, q) = (self.build(a, &mut fuel), self.build(b, &mut fuel));
                limit(&format!(
                    "AUDIT: walk_eq: yes to different terms ({}): {a:?} {b:?}\n  {}\n  {}",
                    KINDS[kind],
                    self.show(p, 9),
                    self.show(q, 9)
                ))
            }
        }
    }

    // ---------------------------------------------------------------------------------------- the judge
    fn audit_equal(&mut self, a: Cl, b: Cl) -> Option<bool> {
        let mut fuel = FUEL;
        let (p, q) = (self.build(a, &mut fuel), self.build(b, &mut fuel));
        let mut memo = IdMap::default();
        let (p, q) = (self.nf(p, &mut memo, &mut fuel), self.nf(q, &mut memo, &mut fuel));
        let r = self.alike(p, q, &mut IdSet::default());
        if fuel == 0 {
            None
        } else {
            Some(r)
        }
    }
    /// The closure as a term: the variables of the context without a value are opaque cells.
    fn build(&mut self, x: Cl, fuel: &mut u32) -> u32 {
        assert!(x.k == 0);
        if x.n == 0 {
            return self.build_var(x.e, fuel);
        }
        let s = env(x.e).ls;
        let (ps, ls) = if s == 0 { (vec![], 0) } else { self.lv.sub_parts(s) };
        self.build_in(x.n, 0, x.e, &ps, ls, &mut IdMap::default(), fuel)
    }
    fn build_var(&mut self, p: u32, fuel: &mut u32) -> u32 {
        if let Some(&c) = self.cl.chain.get(p as usize) {
            let c = self.cl.cells[c as usize];
            if c.val != 0 {
                return self.build(cl(c.val, ctx_env(p as usize)), fuel);
            }
        }
        let s = self.mk_sort(0);
        self.mk_cell(s, p.min(60_000), 0)
    }
    fn build_in(
        &mut self,
        n: u32,
        d: u32,
        e: u32,
        ps: &[NameId],
        ls: LevelsId,
        memo: &mut IdMap<(u32, u32), u32>,
        fuel: &mut u32,
    ) -> u32 {
        let r = *nd(n);
        if *fuel == 0 || self.ex.loose(n) <= d && r.cell == 0 && (ps.is_empty() || r.flags & F_LP == 0) {
            return n;
        }
        if let Some(&m) = memo.get(&(n, d)) {
            return m;
        }
        *fuel -= 1;
        let m = match r.tag {
            BVAR => {
                let i = r.a - d;
                if i >= env(e).len {
                    limit("AUDIT: walk_audit: a variable outside its environment")
                }
                let [n, e] = entry(e, i);
                self.build(cl(n, e), fuel)
            }
            CELL => match self.cl.chain.iter().position(|&c| self.cl.cells[c as usize].node == n) {
                Some(p) => self.build_var(p as u32, fuel),
                None => n,
            },
            SORT => {
                let l = self.lv.subst(r.a, ps, ls);
                self.mk_sort(l)
            }
            CONST => {
                let l = self.lv.subst_list(r.b, ps, ls);
                self.mk_const(r.a, l)
            }
            APP => {
                let a = self.build_in(r.a, d, e, ps, ls, memo, fuel);
                let b = self.build_in(r.b, d, e, ps, ls, memo, fuel);
                self.mk_app(a, b)
            }
            LAM => {
                let a = self.build_in(r.a, d, e, ps, ls, memo, fuel);
                let b = self.build_in(r.b, d + 1, e, ps, ls, memo, fuel);
                self.mk_lam(a, b)
            }
            PI => {
                let a = self.build_in(r.a, d, e, ps, ls, memo, fuel);
                let b = self.build_in(r.b, d + 1, e, ps, ls, memo, fuel);
                self.mk_pi(a, b)
            }
            LET => {
                let (a, b) =
                    (self.build_in(r.a, d, e, ps, ls, memo, fuel), self.build_in(r.b, d, e, ps, ls, memo, fuel));
                let c = self.build_in(r.c, d + 1, e, ps, ls, memo, fuel);
                self.mk_let(a, b, c)
            }
            PROJ => {
                let c = self.build_in(r.c, d, e, ps, ls, memo, fuel);
                self.mk_proj(r.a, r.b, c)
            }
            _ => n,
        };
        memo.insert((n, d), m);
        m
    }
    /// Beta-let normal form.
    fn nf(&mut self, n: u32, memo: &mut IdMap<u32, u32>, fuel: &mut u32) -> u32 {
        if *fuel == 0 {
            return n;
        }
        let r = *nd(n);
        if r.tag <= CONST {
            return n;
        }
        if let Some(&m) = memo.get(&n) {
            return m;
        }
        *fuel -= 1;
        let m = match r.tag {
            APP => {
                let f = self.nf(r.a, memo, fuel);
                if nd(f).tag == LAM {
                    let b = self.instantiate(nd(f).b, r.b);
                    self.nf(b, memo, fuel)
                } else {
                    let a = self.nf(r.b, memo, fuel);
                    self.mk_app(f, a)
                }
            }
            LET => {
                let b = self.instantiate(r.c, r.b);
                self.nf(b, memo, fuel)
            }
            LAM => {
                let a = self.nf(r.a, memo, fuel);
                let b = self.nf(r.b, memo, fuel);
                self.mk_lam(a, b)
            }
            PI => {
                let a = self.nf(r.a, memo, fuel);
                let b = self.nf(r.b, memo, fuel);
                self.mk_pi(a, b)
            }
            PROJ => {
                let c = self.nf(r.c, memo, fuel);
                self.mk_proj(r.a, r.b, c)
            }
            _ => n,
        };
        memo.insert(n, m);
        m
    }
    fn alike(&mut self, a: u32, b: u32, seen: &mut IdSet<(u32, u32)>) -> bool {
        if a == b || !seen.insert((a, b)) {
            return true;
        }
        let (p, q) = (*nd(a), *nd(b));
        if p.tag != q.tag {
            return false;
        }
        match p.tag {
            BVAR => p.a == q.a,
            SORT => self.lv.eq(p.a, q.a),
            CONST => p.a == q.a && self.lv.eq_lists(p.b, q.b),
            APP => {
                let ((f, xs), (g, ys)) = (self.spine(a), self.spine(b));
                if xs.len() != ys.len() || !self.alike(f, g, seen) {
                    return false;
                }
                let mask = if nd(f).tag == CONST { self.tele(nd(f).a).pmask } else { 0 };
                (0..xs.len()).all(|i| i < 64 && mask >> i & 1 != 0 || self.alike(xs[i], ys[i], seen))
            }
            LAM | PI => self.alike(p.a, q.a, seen) && self.alike(p.b, q.b, seen),
            PROJ => p.a == q.a && p.b == q.b && self.alike(p.c, q.c, seen),
            NAT => self.ex.natval(a) == self.ex.natval(b),
            STR | BYTES => p.a == q.a,
            _ => false,
        }
    }

    // ---------------------------------------------------------------------------------------- closures at random
    /// t, whose loose variables are the context's, as a closure.
    fn rep(&mut self, t: u32, deep: u32) -> Cl {
        if dice(8) == 0 {
            return cl(t, self.cl.here());
        }
        for poly in [dice(2) == 0, false] {
            let mut r = Rep { out: vec![], s: 0, ps: vec![], ls: vec![], bad: false, deep };
            if poly {
                self.rep_levels(t, &mut r)
            }
            let n = self.rep_in(t, 0, &mut r);
            if r.bad {
                continue;
            }
            // slots that nobody reads
            while dice(4) == 0 {
                r.out.push([0, u32::MAX])
            }
            let (e, off) = self.cl.new_env(r.out.len() as u32, r.s);
            for (i, &s) in r.out.iter().rev().enumerate() {
                *slot(off + i as u32) = s
            }
            return cl(n, e);
        }
        cl(t, self.cl.here())
    }
    /// A substitution whose values are levels of t, or of a constant from anywhere.
    fn rep_levels(&mut self, t: u32, r: &mut Rep) {
        let (mut n, mut ls) = (t, 0);
        for _ in 0..12 {
            let x = nd(n);
            n = match x.tag {
                CONST if x.b != 0 => {
                    ls = x.b;
                    break;
                }
                APP => {
                    if dice(3) == 0 {
                        x.b
                    } else {
                        x.a
                    }
                }
                LAM | PI | LET => {
                    if dice(2) == 0 {
                        x.b
                    } else {
                        x.a
                    }
                }
                PROJ => x.c,
                _ => id_of(1 + dice(self.ex.filed() as u32 - 1)),
            };
        }
        if ls == 0 {
            return;
        }
        let mut v = self.lv.list(ls).to_vec();
        if dice(3) == 0 {
            v.reverse()
        }
        let i = inf(nd(n).a);
        if self.lv.params(i.up).len() != v.len() {
            return;
        }
        let l = self.lv.mk_list(&v);
        r.s = self.lv.sub(i.up, l);
        if r.s == 0 {
            return;
        }
        r.ps = self.lv.params(i.up).to_vec();
        r.ls = v;
    }
    fn rep_level(&mut self, l: LevelId, r: &mut Rep) -> LevelId {
        if r.s == 0 {
            return l;
        }
        if !self.lv.has_param(l) && dice(4) == 0 {
            return l;
        }
        if let Some(i) = r.ls.iter().position(|&x| x == l) {
            return self.lv.mk(LNode::Param(r.ps[i]));
        }
        if let LNode::Succ(m) = self.lv.get(l) {
            let m = self.rep_level(m, r);
            return self.lv.mk(LNode::Succ(m));
        }
        if self.lv.params_within(l, &[]) {
            return l;
        }
        // the substitution must leave it alone
        let v = self.lv.mk_list(&r.ls.clone());
        if self.lv.subst(l, &r.ps.clone(), v) != l {
            r.bad = true
        }
        l
    }
    /// n, d binders inside t.
    fn rep_in(&mut self, n: u32, d: u32, r: &mut Rep) -> u32 {
        let x = *nd(n);
        let len = self.cl.chain.len() as u32;
        if x.tag == BVAR {
            if x.a < d {
                return n;
            }
            let i = x.a - d;
            let p = len - 1 - i;
            let c = self.cl.cells[self.cl.chain[p as usize] as usize].node;
            let v = match dice(6) {
                0 => [self.mk_bvar(i), self.cl.here()],
                1 if c != 0 && nd(c).tag == CELL => [c, 0],
                _ => *slot(p),
            };
            return self.rep_out(v, d, r);
        }
        let free = d < 60 && x.flags & F_WIDE == 0 && x.mask & ((1 << d) - 1) == 0;
        if free && r.deep < 3 && r.out.len() < 12 && dice(9) == 0 {
            let m = self.lower(n, d);
            let c = self.rep(m, r.deep + 1);
            return self.rep_out([c.n, c.e], d, r);
        }
        if r.deep < 3 && dice(if x.tag == APP && nd(x.a).tag == BVAR { 3 } else { 10 }) == 0 {
            // n as a redex: a child, or nothing, is taken out as variable 0
            let up = |k: &mut Kernel, m: u32| k.lift(m, 0, 1);
            let v = self.mk_bvar(0);
            let (u, b) = match (x.tag, dice(3)) {
                (APP, 0) => {
                    let a = up(self, x.a);
                    (x.b, self.mk_app(a, v))
                }
                (APP, 1) => {
                    let b = up(self, x.b);
                    (x.a, self.mk_app(v, b))
                }
                (PROJ, 0 | 1) => (x.c, self.mk_proj(x.a, x.b, v)),
                (LAM, 0) => {
                    let b = self.lift(x.b, 1, 1);
                    (x.a, self.mk_lam(v, b))
                }
                (PI, 0) => {
                    let b = self.lift(x.b, 1, 1);
                    (x.a, self.mk_pi(v, b))
                }
                _ => (id_of(1 + dice(40)), up(self, n)),
            };
            if self.ex.loose(u) <= len + d {
                let s = self.mk_sort(0);
                let m = if dice(2) == 0 {
                    self.mk_let(s, u, b)
                } else {
                    let f = self.mk_lam(s, b);
                    self.mk_app(f, u)
                };
                r.deep += 1;
                let m = self.rep_kids(m, d, r);
                r.deep -= 1;
                return m;
            }
        }
        self.rep_kids(n, d, r)
    }
    fn rep_out(&mut self, v: [u32; 2], d: u32, r: &mut Rep) -> u32 {
        let i = r.out.iter().position(|&y| y == v && dice(4) != 0).unwrap_or(r.out.len());
        if i == r.out.len() {
            r.out.push(v)
        }
        self.mk_bvar(d + i as u32)
    }
    fn rep_kids(&mut self, n: u32, d: u32, r: &mut Rep) -> u32 {
        let x = *nd(n);
        match x.tag {
            APP => {
                let a = self.rep_in(x.a, d, r);
                let b = self.rep_in(x.b, d, r);
                self.mk_app(a, b)
            }
            LAM => {
                let a = self.rep_in(x.a, d, r);
                let b = self.rep_in(x.b, d + 1, r);
                self.mk_lam(a, b)
            }
            PI => {
                let a = self.rep_in(x.a, d, r);
                let b = self.rep_in(x.b, d + 1, r);
                self.mk_pi(a, b)
            }
            LET => {
                let a = self.rep_in(x.a, d, r);
                let b = self.rep_in(x.b, d, r);
                let c = self.rep_in(x.c, d + 1, r);
                self.mk_let(a, b, c)
            }
            PROJ => {
                let c = self.rep_in(x.c, d, r);
                self.mk_proj(x.a, x.b, c)
            }
            SORT => {
                let l = self.rep_level(x.a, r);
                self.mk_sort(l)
            }
            CONST if x.b != 0 => {
                let v: Vec<u32> = self.lv.list(x.b).to_vec().into_iter().map(|l| self.rep_level(l, r)).collect();
                let l = self.lv.mk_list(&v);
                self.mk_const(x.a, l)
            }
            _ => n,
        }
    }
    /// n without its lowest d variables, which it does not mention.
    fn lower(&mut self, n: u32, d: u32) -> u32 {
        if d == 0 {
            return n;
        }
        // they are not read: anything closed may stand for them
        let s = self.mk_sort(0);
        self.instantiate_rev(n, &vec![s; d as usize])
    }

    // ---------------------------------------------------------------------------------------- one change
    /// n with one place changed; it need not be well typed: a yes says that two terms are the same, whatever they are.
    pub(super) fn twist(&mut self, n: u32, d: u32, len: u32) -> u32 {
        let r = *nd(n);
        let z = dice(8);
        if d < 14 && dice(5) != 0 {
            match r.tag {
                APP if z < 5 => {
                    let b = self.twist(r.b, d + 1, len);
                    return self.mk_app(r.a, b);
                }
                APP => {
                    let a = self.twist(r.a, d + 1, len);
                    return self.mk_app(a, r.b);
                }
                LAM | PI => {
                    let (a, b) =
                        if z < 3 { (self.twist(r.a, d + 1, len), r.b) } else { (r.a, self.twist(r.b, d + 1, len + 1)) };
                    return if r.tag == LAM { self.mk_lam(a, b) } else { self.mk_pi(a, b) };
                }
                LET => {
                    let (a, b, c) = (
                        r.a,
                        if z < 4 { self.twist(r.b, d + 1, len) } else { r.b },
                        if z < 4 { r.c } else { self.twist(r.c, d + 1, len + 1) },
                    );
                    return self.mk_let(a, b, c);
                }
                PROJ => {
                    let c = self.twist(r.c, d + 1, len);
                    return self.mk_proj(r.a, r.b, c);
                }
                _ => {}
            }
        }
        match r.tag {
            APP => match z {
                0 => r.a,
                1 => r.b,
                2 => {
                    let b = self.lift(r.b, 0, 1);
                    let f = self.mk_app(r.a, b);
                    let f = self.lift(f, 0, 1);
                    let s = self.mk_sort(0);
                    self.mk_lam(s, f)
                }
                // an argument twice, or two of them exchanged
                3 | 4 => {
                    let (h, mut v) = self.spine(n);
                    let (i, j) = (dice(v.len() as u32) as usize, dice(v.len() as u32) as usize);
                    v[i] = v[j];
                    self.mk_apps(h, &v)
                }
                5 => {
                    let (h, mut v) = self.spine(n);
                    let (i, j) = (dice(v.len() as u32) as usize, dice(v.len() as u32) as usize);
                    v.swap(i, j);
                    self.mk_apps(h, &v)
                }
                6 => self.mk_app(n, r.b),
                _ => {
                    let v = self.mk_nat64(z as u64);
                    self.mk_app(r.a, v)
                }
            },
            LAM => self.mk_pi(r.a, r.b),
            PI => {
                if z < 4 {
                    self.mk_lam(r.a, r.b)
                } else {
                    self.mk_pi(r.a, r.a)
                }
            }
            BVAR => match z {
                0..=2 => self.mk_bvar(r.a + 1),
                3 | 4 => self.mk_bvar(r.a.saturating_sub(1)),
                _ => self.mk_bvar(dice(len.max(1))),
            },
            SORT => {
                let l = if z < 4 { self.lv.mk(LNode::Succ(r.a)) } else { 0 };
                self.mk_sort(l)
            }
            CONST => {
                let mut ls = self.lv.list(r.b).to_vec();
                if ls.is_empty() || z == 0 {
                    // another constant with as many levels
                    for _ in 0..50 {
                        let o = nd(id_of(1 + dice(self.ex.filed() as u32 - 1)));
                        if o.tag == CONST && self.lv.list(o.b).len() == ls.len() {
                            return self.mk_const(o.a, r.b);
                        }
                    }
                    return n;
                }
                let i = dice(ls.len() as u32) as usize;
                if z < 4 {
                    ls.rotate_left(1)
                } else {
                    ls[i] = self.lv.mk(LNode::Succ(ls[i]))
                }
                let l = self.lv.mk_list(&ls);
                self.mk_const(r.a, l)
            }
            PROJ => match z {
                0..=2 => self.mk_proj(r.a, r.b + 1, r.c),
                3 | 4 => self.mk_proj(r.a, r.b ^ 1, r.c),
                _ => {
                    // another structure
                    for _ in 0..50 {
                        let o = nd(id_of(1 + dice(self.ex.filed() as u32 - 1)));
                        if o.tag == CONST && o.a != r.a || o.tag == PROJ {
                            return self.mk_proj(o.a, r.b, r.c);
                        }
                    }
                    n
                }
            },
            NAT => self.mk_nat64(z as u64),
            _ => n,
        }
    }
    /// x with one slot, or the substitution of its environment, changed.
    fn twist_env(&mut self, x: Cl) -> Option<Cl> {
        let o = *env(x.e);
        let mut ls = o.ls;
        let (e, off) = self.cl.new_env(o.len, 0);
        unsafe { std::ptr::copy(slot(o.off) as *const [u32; 2], slot(off), o.len as usize) }
        if ls != 0 && dice(3) == 0 {
            let (ps, l) = self.lv.sub_parts(ls);
            let mut v = self.lv.list(l).to_vec();
            if dice(2) == 0 {
                v.rotate_left(1)
            } else {
                let i = dice(v.len() as u32) as usize;
                v[i] = self.lv.mk(LNode::Succ(v[i]))
            }
            let (up, l) = (self.lv.params_id(&ps), self.lv.mk_list(&v));
            ls = self.lv.sub(up, l);
        } else if o.len == 0 {
            return None;
        } else {
            let i = dice(o.len);
            let [n, m] = *slot(off + i);
            let v = match dice(4) {
                0 => *slot(off + dice(o.len)),
                1 => {
                    let p = dice(self.cl.chain.len() as u32 + 1);
                    if p == 0 {
                        return None;
                    }
                    *slot(p - 1)
                }
                _ if n == 0 => {
                    if m == 0 || m == u32::MAX {
                        return None;
                    } else {
                        *slot(m - 1)
                    }
                }
                _ => {
                    let l = env(m).len;
                    let v = self.twist(n, 0, l);
                    if self.ex.loose(v) > l {
                        return None;
                    }
                    [v, m]
                }
            };
            if v == [0, u32::MAX] {
                return None;
            }
            *slot(off + i) = v;
        }
        unsafe { (*env_at(e)).ls = ls }
        Some(cl(x.n, e))
    }
}
/// Nodes of n as a tree, up to max.
fn size(n: u32, max: u32) -> u32 {
    let r = nd(n);
    let ks: &[u32] = match r.tag {
        APP | LAM | PI => &[r.a, r.b],
        LET => &[r.a, r.b, r.c],
        PROJ => &[r.c],
        _ => &[],
    };
    let mut s = 1;
    for &k in ks {
        if s >= max {
            break;
        }
        s += size(k, max - s);
    }
    s
}
