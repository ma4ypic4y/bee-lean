//! Engine: equality of closures. Closures without local binders are built and compared by id, then as nodes; below
//! binders two terms are walked side by side and nothing is built before two heads differ.
use crate::clo::*;
use crate::engine::*;
use crate::engine_head::OPEN;
use crate::heap::*;
use crate::info::*;
use crate::kernel::*;
use std::arch::x86_64::*;

/// Pairs of binders one question may pass; more is exit 2: each has a number of its own.
const BINDERS: u32 = if cfg!(tiny) { 33_000 } else { u32::MAX };

/// Closures of this much work without local binders are built and compared as nodes; smaller ones are walked.
const BUILD: u8 = 1;
/// No environment is made for an unfolding when the slots are used up to here.
const SOFT: u32 = 1 << 25;
#[inline(always)]
fn els(e: u32) -> u32 {
    env(e).ls
}

impl Kernel {
    /// The variable at the head of a closure is looked up, a lambda found there takes its arguments; closed nodes lose
    /// their environment.
    #[inline(always)]
    pub(crate) fn e_norm(&mut self, mut x: Cl) -> Cl {
        loop {
            if x.n == 0 {
                return x;
            }
            let r = nd(x.n);
            if r.tag == BVAR {
                if r.a < x.k {
                    return x;
                }
                let [n, e] = entry(x.e, r.a - x.k);
                x = Cl { n, e, k: 0 };
                continue;
            }
            if r.bound_by(x.k) && (x.e == 0 || r.flags & F_LP == 0 || els(x.e) == 0) {
                x.e = 0;
                if r.range == 0 {
                    x.k = 0;
                    return x;
                }
            }
            if r.tag == APP {
                let h = nd(r.head);
                if h.tag == BVAR && h.a >= x.k {
                    let [n, e] = entry(x.e, h.a - x.k);
                    if n != 0 && (nd(n).tag == LAM || nd(n).tag == BVAR) {
                        if let Some(y) = self.e_beta_clo(x, Cl { n, e, k: 0 }) {
                            x = y;
                            continue;
                        }
                    }
                }
            }
            return x;
        }
    }
    /// Does one unfolding of x show the head of y?
    #[inline(always)]
    fn e_meets(&mut self, x: &Rec, y: &Rec) -> bool {
        let i = self.e_look_def(nd(x.head).a);
        if i.seen & S_VIS == 0 {
            return false;
        }
        let (b, h) = (nd(nd(i.body).head), nd(y.head));
        b.tag == h.tag && b.tag != BVAR && (b.tag != CONST || b.a == h.a) || b.tag == BVAR && nd(i.body).tag == BVAR
    }
    /// How far from the ground the head is: -1 it stays, -2 nobody knows without reducing, else the height of the
    /// definition.
    #[inline(always)]
    fn e_side_head(&self, h: &Rec) -> i64 {
        match h.tag {
            CONST => {
                let i = inf(h.a);
                match i.kind {
                    K_DEF => i.height as i64,
                    K_IND | K_CTOR | K_INERT | K_QMK => -1,
                    _ => -2,
                }
            }
            SORT | PI => -1,
            _ => -2,
        }
    }
    #[inline(always)]
    fn e_look_def(&mut self, name: u32) -> &'static Info {
        let i = inf(name);
        if i.seen & S_LOOK == 0 {
            look_def_slow(name)
        }
        i
    }
    /// One unfolding of the definition at the head of x, without building: only when it takes exactly the arguments
    /// that are there.
    fn e_delta_clo(&mut self, x: Cl) -> Option<Cl> {
        let r = nd(x.n);
        let h = nd(r.head);
        let i = self.e_look_def(h.a);
        let k = i.nlam as u32;
        if i.seen & S_VIS == 0 || i.op != 0 || nargs(x.n) != k as usize {
            return None;
        }
        let ls = self.e_const_sub(r.head, i, els(x.e));
        let br = nd(i.body);
        if br.range == 0 && (br.flags & F_LP == 0 || ls == 0) {
            return Some(Cl { n: i.body, e: 0, k: 0 });
        }
        if self.cl.stop > SOFT {
            return None;
        }
        let (e, off) = self.e_env(k, ls);
        let mut n = x.n;
        for i in (0..k).rev() {
            let r = nd(n);
            *slot(off + i) = if br.range as u32 <= crate::heap::MASK_BITS && br.mask >> (k - 1 - i) & 1 == 0 {
                [r.b, 0]
            } else {
                let c = self.e_look(r.b, x.e, x.k);
                if c.k == 0 {
                    [c.n, c.e]
                } else {
                    [self.e_force(c), 0]
                }
            };
            n = r.a;
        }
        Some(Cl { n: i.body, e, k: 0 })
    }
    /// The spine x whose head is the lambda l: the body with the arguments as closures; nothing is built.
    #[inline(never)]
    fn e_beta_clo(&mut self, x: Cl, mut l: Cl) -> Option<Cl> {
        while nd(l.n).tag == BVAR {
            let [n, e] = entry(l.e, nd(l.n).a);
            l = Cl { n, e, k: 0 };
            if n == 0 {
                return None;
            }
        }
        let k = nargs(x.n) as u32;
        let mut b = l.n;
        for _ in 0..k {
            let r = nd(b);
            if r.tag != LAM {
                return None;
            }
            b = r.b
        }
        let br = nd(b);
        if br.range == 0 && (br.flags & F_LP == 0 || els(l.e) == 0) {
            return Some(Cl { n: b, e: 0, k: 0 });
        }
        let le = *env(l.e);
        if self.cl.stop > SOFT {
            return None;
        }
        let (e, off) = self.e_env(le.len + k, le.ls);
        copy_slots(le.off, off, le.len);
        let mut n = x.n;
        for i in (0..k).rev() {
            let r = nd(n);
            let y = nd(r.b);
            let read = br.range as u32 > crate::heap::MASK_BITS || br.mask >> (k - 1 - i) & 1 != 0;
            *slot(off + le.len + i) = if !read || y.range == 0 && (y.flags & F_LP == 0 || els(x.e) == 0) {
                [r.b, 0]
            } else if x.k == 0 {
                if y.tag == BVAR {
                    entry(x.e, y.a)
                } else {
                    [r.b, x.e]
                }
            } else {
                // `e_force` looks through this function before it asks
                crate::tables::deep();
                [self.e_force(Cl { n: r.b, ..x }), 0]
            };
            n = r.a;
        }
        Some(Cl { n: b, e, k: 0 })
    }
    pub(crate) fn cw(&mut self, x: Cl, y: Cl) -> bool {
        if x == y {
            return true;
        }
        let (x, y) = (self.e_norm(x), self.e_norm(y));
        x == y || self.cw1(x, y)
    }
    /// Two closures without local binders are built.
    #[inline(never)]
    fn cw_build(&mut self, x: Cl, y: Cl) -> bool {
        // a closed node without levels stands for itself: no environment is made or looked at
        let a = if x.e == 0 && x.n != 0 && nd(x.n).range == 0 { x.n } else { self.e_force(x) };
        let b = if y.e == 0 && y.n != 0 && nd(y.n).range == 0 { y.n } else { self.e_force(y) };
        self.e_conv(a, b)
    }
    /// Two closures are equal by their arguments, and Lean's kernel computes them before it looks at those.
    #[inline(never)]
    fn cw_follow(&mut self, x: Cl, y: Cl) -> bool {
        let i = inf(nd(nd(x.n).head).a);
        if i.kind == K_REC {
            // what the recursor takes apart is computed whatever variables there are
            let n = nargs(x.n);
            if !self.takes_apart(i, x, n) && !self.takes_apart(i, y, n) {
                return true;
            }
        } else if self.cl_open(x, 2, true) || !self.computes(x.n) || self.cl_open(y, 3, true) {
            return true;
        }
        // as they are written: `e_force` makes the very steps in which they differ
        let (a, b) = (self.e_written(x, &mut IdMap::default()), self.e_written(y, &mut IdMap::default()));
        if i.kind == K_REC || nd(a).cell | nd(b).cell == 0 {
            self.e_follow(a, b, false)
        }
        !self.en.over
    }
    /// True: the term of a closure has a variable in it. False says nothing: it is looked for a few environments deep.
    pub(crate) fn cl_open(&self, x: Cl, deep: u32, own: bool) -> bool {
        let r = nd(x.n);
        if r.cell != 0 {
            return true;
        }
        if r.range as u32 > crate::heap::MASK_BITS || deep == 0 {
            return false;
        }
        let mut m = r.mask;
        while m != 0 {
            let i = m.trailing_zeros();
            m &= m - 1;
            if i < x.k {
                if own {
                    return true;
                }
                continue;
            }
            let [n, e] = entry(x.e, i - x.k);
            if n == 0 {
                if !own && e as usize >= self.cl.chain.len() {
                    continue;
                }
                // a binder of the running comparison lies behind the context
                if e as usize >= self.cl.chain.len() || self.cl.cells[self.cl.chain[e as usize] as usize].val == 0 {
                    return true;
                }
            } else if self.cl_open(Cl { n, e, k: 0 }, deep - 1, own) {
                return true;
            }
        }
        false
    }
    /// `cw` for two closures that `e_norm` has seen and that differ.
    #[inline(always)]
    fn cw1(&mut self, x: Cl, y: Cl) -> bool {
        self.en.cw += 1;
        if self.en.over {
            return false;
        }
        if x.k | y.k == 0 && x.n != 0 && y.n != 0 {
            let (wx, wy) = (nd(x.n).work, nd(y.n).work);
            // Most pairs are one term under two spellings: both are built, and one id settles it. With no environment
            // on either side there is nothing to build, and two binders have to be walked here, for `e_conv` would send
            // them back.
            if x.e | y.e != 0 && wx.max(wy) >= BUILD {
                // Both sides are normalized, with no local binder. A shared
                // node reads only its loose variables and level parameters.
                // Compare exact (node, environment) pairs before building.
                if x.n == y.n {
                    let r = nd(x.n);
                    if r.flags & F_WIDE == 0 && (r.flags & F_LP == 0 || els(x.e) == els(y.e)) {
                        let mut m = r.mask;
                        while m != 0 {
                            let i = m.trailing_zeros();
                            if entry(x.e, i) != entry(y.e, i) {
                                break;
                            }
                            m &= m - 1;
                        }
                        if m == 0 {
                            return true;
                        }
                    }
                }
                return self.cw_build(x, y);
            }
        }
        self.cw_walk(x, y)
    }
    #[inline(always)]
    fn cw_walk(&mut self, x: Cl, y: Cl) -> bool {
        if self.en.cw - self.en.cw0 > 48 && nd(x.n).tag != BVAR {
            return self.cw_walk_memo(x, y);
        }
        self.cw_go(x, y)
    }
    /// A long comparison meets the same pair of closures again and again.
    #[inline(never)]
    fn cw_walk_memo(&mut self, x: Cl, y: Cl) -> bool {
        let l = if x.k | y.k == 0 { 0 } else { self.en.locid };
        let key = [x.n, x.e, x.k, y.n, y.e, y.k, l, self.en.check];
        let s = unsafe {
            let h = _mm_crc32_u64(l as u64, x.n as u64 | (y.n as u64) << 32);
            _mm_crc32_u64(h, x.e as u64 | (y.e as u64) << 32) as usize & 0x3FFF
        };
        if self.en.cwm[s] == key {
            return true;
        }
        let r = self.cw_go(x, y);
        if r && !self.en.over {
            self.en.cwm[s] = key
        }
        r
    }
    /// Never written into `cw`, nor `e_cw_args` into this: a nest goes through both at each level, and with a profile the
    /// compiler had put the whole of it into `cw`, so each level paid for two frames of it.
    #[inline(never)]
    fn cw_go(&mut self, x: Cl, y: Cl) -> bool {
        #[cfg(not(any(audit, shadow)))]
        {
            let sp = sp_now();
            if sp < self.en.sp_min {
                limit("too deep")
            }
            if self.en.ptop > PMAX {
                limit("too deep")
            }
        }
        #[cfg(any(audit, shadow))]
        self.e_deep();
        if x.n == 0 || y.n == 0 {
            return self.cw_build(x, y);
        }
        let mut failed = false;
        let (rx, ry) = (nd(x.n), nd(y.n));
        if x.n == y.n
            && x.k == y.k
            && rx.range as u32 <= crate::heap::MASK_BITS
            && rx.tag != BVAR
            && (rx.flags & F_LP == 0 || els(x.e) == els(y.e))
        {
            // one node read in two environments: the variables it reads
            let mut m = if x.k > crate::heap::MASK_BITS - 1 { 0 } else { rx.mask >> x.k };
            let mut ok = true;
            while m != 0 {
                let i = m.trailing_zeros();
                m &= m - 1;
                let ([n, e], [p, f]) = (entry(x.e, i), entry(y.e, i));
                if (n, e) != (p, f) && !self.cw(Cl { n, e, k: 0 }, Cl { n: p, e: f, k: 0 }) {
                    ok = false;
                    break;
                }
            }
            if self.en.over {
                return false;
            }
            if ok {
                return true;
            }
        }
        if rx.tag == ry.tag {
            match rx.tag {
                // one local binder; two may still be proofs of one proposition or members of a unit-like type
                BVAR if rx.a == ry.a => return true,
                PI | LAM => {
                    let (dx, dy) = (Cl { n: rx.a, ..x }, Cl { n: ry.a, ..y });
                    if !self.cw(dx, dy) {
                        return false;
                    }
                    let ln = self.en.ln;
                    if ln == self.en.locs.len() {
                        self.en.locs.push((dx, 0))
                    } else {
                        self.en.locs[ln] = (dx, 0)
                    }
                    self.en.ln = ln + 1;
                    let l = std::mem::replace(&mut self.en.locid, self.en.nextloc);
                    if self.en.nextloc == BINDERS {
                        limit("too many binders in one comparison")
                    }
                    self.en.nextloc += 1;
                    let r = self.cw(Cl { n: rx.b, e: x.e, k: x.k + 1 }, Cl { n: ry.b, e: y.e, k: y.k + 1 });
                    self.en.locid = l;
                    self.en.ln = ln;
                    return r;
                }
                SORT => {
                    let (l, m) = (self.lv.sub_level(rx.a, els(x.e)), self.lv.sub_level(ry.a, els(y.e)));
                    return self.e_level_eq(l, m);
                }
                APP if rx.range > 0 || ry.range > 0 || x.e != 0 || y.e != 0 => {
                    let (hx, hy) = (nd(rx.head), nd(ry.head));
                    if rx.nargs == ry.nargs && hx.tag == CONST && hy.tag == CONST && hx.a == hy.a {
                        let (lx, ly) = (els(x.e), els(y.e));
                        let same = hx.b == hy.b && lx == ly || {
                            let (l, m) = (self.lv.sub_list(hx.b, lx), self.lv.sub_list(hy.b, ly));
                            self.e_levels_eq(l, m)
                        };
                        if same {
                            let i = self.tele(hx.a);
                            let k = nargs(x.n);
                            let mask = if k <= i.arity as usize { i.pmask } else { 0 };
                            if k == nargs(y.n) {
                                if !Self::e_has_budget(i) {
                                    let r = self.e_cw_args(x, y, k, mask);
                                    if self.en.over {
                                        return false;
                                    }
                                    if r {
                                        return !i.computed() || self.cw_follow(x, y);
                                    }
                                    if i.kind == K_IND {
                                        return false;
                                    }
                                    failed = true;
                                } else {
                                    let lim = self.e_open_probe(self.e_budget(i));
                                    let r = self.e_cw_args(x, y, k, mask);
                                    let dry = self.e_close_probe(lim);
                                    if self.en.over {
                                        return false;
                                    }
                                    if r && !dry {
                                        return i.kind != K_REC && !i.computed() || self.cw_follow(x, y);
                                    }
                                    if i.kind == K_IND && !dry {
                                        return false;
                                    }
                                    if dry && (i.kind != K_DEF || self.en.trial) {
                                        // built: `e_probe_again` has a limit for the reduction too, and what ran dry in
                                        // a trial is not marked (`e_vain`)
                                        self.en.dry += !self.en.trial as u32;
                                        return self.cw_build(x, y);
                                    }
                                    failed = true;
                                }
                            }
                        }
                    } else if rx.nargs == ry.nargs && hx.tag == BVAR {
                        // the same variable applied to arguments (a lambda there is gone after `e_norm`)
                        let p = if hx.a < x.k { [hx.a, u32::MAX] } else { entry(x.e, hx.a - x.k) };
                        let q = if hy.tag != BVAR {
                            [ry.head, 0]
                        } else if hy.a < y.k {
                            [hy.a, u32::MAX]
                        } else {
                            entry(y.e, hy.a - y.k)
                        };
                        if p == q && (hy.tag == BVAR || hy.range == 0 && hy.flags & F_LP == 0) {
                            let k = nargs(x.n);
                            if k == nargs(y.n) && self.e_cw_args(x, y, k, 0) {
                                return true;
                            }
                            if self.en.over {
                                return false;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if (rx.range > 0 || ry.range > 0 || x.e != 0 || y.e != 0) && rx.tag != BVAR && ry.tag != BVAR {
            let (hx, hy) = (nd(rx.head), nd(ry.head));
            let (u, v) = (self.e_side_head(hx), self.e_side_head(hy));
            if u != v && u != -2 && v != -2 {
                // different heights, or a definition against something that stays: the higher one is unfolded where it
                // stands
                if u > v {
                    if self.e_meets(rx, ry) {
                        if let Some(z) = self.e_delta_clo(x) {
                            if self.e_tick() {
                                return false;
                            }
                            return self.cw(z, y);
                        }
                    }
                } else if self.e_meets(ry, rx) {
                    if let Some(z) = self.e_delta_clo(y) {
                        if self.e_tick() {
                            return false;
                        }
                        return self.cw(x, z);
                    }
                }
            }
        }
        if !failed {
            return self.cw_build(x, y);
        }
        let (a, b) = (self.e_force(x), self.e_force(y));
        if a != b {
            self.e_set_failed(a, b)
        }
        self.e_conv(a, b)
    }
    /// One look: a variable gives its entry, a closed node loses its environment.
    #[inline(always)]
    pub(crate) fn e_look(&self, n: u32, e: u32, k: u32) -> Cl {
        let r = nd(n);
        if r.range == 0 {
            return if r.flags & F_LP == 0 || els(e) == 0 { Cl { n, e: 0, k: 0 } } else { Cl { n, e, k: 0 } };
        }
        if r.tag == BVAR && r.a >= k {
            let [n, e] = entry(e, r.a - k);
            return Cl { n, e, k: 0 };
        }
        Cl { n, e, k }
    }
    /// The arguments of two spines, the first one first (types before values); most pairs are the same closure after
    /// one look.
    #[inline(never)]
    fn e_cw_args(&mut self, x: Cl, y: Cl, k: usize, mask: u64) -> bool {
        if k > 8 || mask != 0 {
            return self.e_cw_args_slow(x, y, k, mask);
        }
        let (mut a, mut b) = (x.n, y.n);
        let same = x.e == y.e && x.k == y.k;
        let same_ls = els(x.e) == els(y.e);
        let mut i = k as u32;
        // The pairs that stay wait in `pairs`, as in `e_cw_args_slow`. Not on the machine's stack: this function calls
        // itself through `cw1`, and what it took there a file nested deep would pay at each level
        let s0 = self.en.pairs.len();
        self.en.pairs.reserve(8);
        let base = self.en.pairs.as_mut_ptr();
        let mut top = s0;
        while i > 0 {
            if a == b {
                let r = nd(a);
                if same || r.range == 0 && (r.flags & F_LP == 0 || same_ls) {
                    break;
                }
            }
            i -= 1;
            let (ra, rb) = (nd(a), nd(b));
            a = ra.a;
            b = rb.a;
            let (m, n) = (ra.b, rb.b);
            if m == n {
                let rm = nd(m);
                if same || rm.range == 0 && (rm.flags & F_LP == 0 || same_ls) {
                    continue;
                }
            }
            let (u, v) = (self.e_norm(Cl { n: m, ..x }), self.e_norm(Cl { n, ..y }));
            if u == v {
                continue;
            }
            unsafe { base.add(top).write((u, v)) };
            top += 1;
        }
        self.e_cw_waiting(s0, top)
    }
    /// The pairs that wait in `pairs` from s0 to top, the last one written first.
    #[inline(always)]
    fn e_cw_waiting(&mut self, s0: usize, mut top: usize) -> bool {
        while top > s0 {
            top -= 1;
            // the slots from `top` on are free for the comparison below
            let (u, v) = unsafe { self.en.pairs.as_ptr().add(top).read() };
            unsafe { self.en.pairs.set_len(top) };
            if !self.cw1(u, v) {
                unsafe { self.en.pairs.set_len(s0) };
                return false;
            }
        }
        true
    }
    /// `e_cw_args` for more than eight arguments or a mask of proof positions.
    #[inline(never)]
    fn e_cw_args_slow(&mut self, x: Cl, y: Cl, k: usize, mask: u64) -> bool {
        let (mut a, mut b) = (x.n, y.n);
        let same = x.e == y.e && x.k == y.k;
        let same_ls = els(x.e) == els(y.e);
        let mut i = k as u32;
        let s0 = self.en.pairs.len();
        self.en.pairs.reserve(k);
        let base = self.en.pairs.as_mut_ptr();
        let mut top = s0;
        while i > 0 {
            if a == b {
                if same {
                    break;
                }
                let r = nd(a);
                if r.range == 0 && (r.flags & F_LP == 0 || same_ls) {
                    break;
                }
            }
            i -= 1;
            let (ra, rb) = (nd(a), nd(b));
            a = ra.a;
            b = rb.a;
            // (not a mask shifted along: one word more on the stack, at each level of a nest)
            if mask.checked_shr(i).unwrap_or(0) & 1 != 0 {
                continue;
            }
            let (m, n) = (ra.b, rb.b);
            if m == n {
                let rm = nd(m);
                if same || rm.range == 0 && (rm.flags & F_LP == 0 || same_ls) {
                    continue;
                }
            }
            let (u, v) = (self.e_norm(Cl { n: m, ..x }), self.e_norm(Cl { n, ..y }));
            if u == v {
                continue;
            }
            unsafe { base.add(top).write((u, v)) };
            top += 1;
        }
        self.e_cw_waiting(s0, top)
    }
}
#[cold]
#[inline(never)]
pub(crate) fn look_def_slow(name: u32) {
    let i = inf_mut(name);
    let (mut b, mut n) = (i.value, 0u32);
    while nd(b).tag == LAM {
        b = nd(b).b;
        n += 1
    }
    let r = nd(b);
    let h = nd(r.head);
    let ok = n < NLAM_MAX as u32
        && match r.tag {
            PI | SORT | BVAR => true,
            APP | CONST => {
                h.tag == CONST && matches!(inf(h.a).kind, K_IND | K_DEF | K_CTOR | K_INERT | K_QMK) || h.tag == BVAR
            }
            _ => false,
        };
    let open = n >= 1 && n < OPEN as u32 && r.flags & F_WIDE == 0;
    let proj = open && r.tag == PROJ && nd(r.c).tag == BVAR && nd(r.c).a < n;
    i.nlam = n.min(NLAM_MAX as u32) as u8;
    i.body = b;
    i.seen |= S_LOOK | if ok { S_VIS } else { 0 } | if open { S_OPEN } else { 0 } | if proj { S_PROJFN } else { 0 };
}
