//! Engine: the head machine. It runs on one node without loose variables: a spine on a stack, arguments built only when
//! somebody reads them.
use crate::engine::*;
use crate::engine_inst::*;
use crate::engine_walk::{look_def_slow, S_LOOK};
use crate::heap::*;
use crate::info::*;
use crate::kernel::*;
use crate::nat::Nat;
use std::arch::x86_64::*;
use std::rc::Rc;

/// Without unfolding constants; everything; one unfolding of the head constant, then as the first.
const M_CORE: u8 = 0;
const M_FULL: u8 = 1;
/// A field of this much work is read on as the closure it is; a smaller one is built, which costs little and is
/// remembered. (tiny: all of them, for the small tests)
const READ_ON: u8 = if cfg!(tiny) { 0 } else { 24 };
const M_STEP: u8 = 2;
/// Native reduction is unavailable for this power or shift.
pub const STUCK: u32 = 0;
const BIG_SHIFT: u64 = 1 << 24;

#[inline(always)]
fn built(n: u32) -> Clo {
    Clo { n, off: 0, len: 0, ls: 0 }
}

impl Kernel {
    #[inline(always)]
    fn e_fc(&mut self, c: Clo) -> u32 {
        if c.len == 0 && c.ls == 0 {
            if c.n & LATE != 0 {
                self.e_thunk(c.n)
            } else {
                c.n
            }
        } else {
            self.e_inst(c.n, c.off, c.len, c.ls, 0)
        }
    }
    /// The argument at place i of the stack, built.
    #[inline(always)]
    fn e_fc_at(&mut self, i: usize) -> u32 {
        let c = self.en.stk[i];
        let v = self.e_fc(c);
        self.en.stk[i] = built(v);
        v
    }
    /// Weak head form without unfolding constants (majors and projected structures are reduced fully).
    #[inline]
    pub(crate) fn e_core(&mut self, n: u32) -> u32 {
        let r = nd(n);
        match r.tag {
            APP => {
                let h = nd(r.head);
                if h.tag == CONST {
                    let k = inf(h.a).kind;
                    if k != K_REC && k != K_LIFT && k != K_QIND {
                        return n;
                    }
                } else if h.tag == CELL && h.c == 0 {
                    return n;
                }
            }
            PROJ | LET => {}
            CELL if r.c != 0 => {}
            _ => return n,
        }
        let m = me(n).core;
        if m != 0 {
            return m;
        }
        let x = self.e_run(n, M_CORE);
        if !self.en.over {
            me(n).core = x;
            if x != n && me(x).core == 0 {
                me(x).core = x
            }
        }
        x
    }
    #[inline]
    pub(crate) fn e_whnf(&mut self, n: u32) -> u32 {
        let r = nd(n);
        match r.tag {
            SORT | PI | LAM | NAT | STR | BYTES => return n,
            APP | CONST => {
                let h = nd(r.head);
                if h.tag == CONST {
                    let k = inf(h.a).kind;
                    if k == K_IND || k == K_INERT || k == K_QMK || k == K_CTOR && h.a != self.en.k.succ_name {
                        return n;
                    }
                } else if h.tag == CELL && h.c == 0 {
                    return n;
                }
            }
            CELL if r.c == 0 => return n,
            _ => {}
        }
        let m = me(n).whnf;
        if m != 0 {
            return m;
        }
        let t0 = self.en.met.len();
        let x = self.e_run(n, M_FULL);
        if !self.en.over {
            me(n).whnf = x;
            me(x).whnf = x;
            for i in t0..self.en.met.len() {
                let q = self.en.met[i];
                #[cfg(audit)]
                {
                    let m = me(q).whnf;
                    if m != 0 && m != x && !self.same_term(m, x) {
                        self.audit_nodes("the step of a recursion", m, x)
                    }
                }
                me(q).whnf = x
            }
        }
        self.en.met.truncate(t0);
        x
    }
    /// One unfolding of the head constant, then `core`. Definitions of a height up to `floor` below a projection stay.
    pub(crate) fn e_step(&mut self, n: u32, floor: u32) -> u32 {
        let i = (n.wrapping_mul(0x9E3779B1) ^ floor.wrapping_mul(0x85EBCA77)) as usize >> 14;
        let e = self.en.sc[i];
        if e[0] == n && e[1] == floor {
            return e[2];
        }
        self.en.floor = floor;
        let x = self.e_run(n, M_STEP);
        if !self.en.over {
            self.en.sc[i] = [n, floor, x]
        }
        x
    }
    fn e_run(&mut self, n: u32, mode: u8) -> u32 {
        self.e_deep();
        let (p0, s0, t0) = (self.en.ptop, self.en.sp, self.en.th.len());
        let r = self.e_run_in(n, mode, s0);
        self.en.th.truncate(t0);
        self.en.ptop = p0;
        self.en.sp = s0;
        r
    }
    fn e_rebuild(&mut self, h: u32, s0: usize) -> u32 {
        let mut v = h;
        while self.en.sp > s0 {
            self.en.sp -= 1;
            let c = self.en.stk[self.en.sp];
            let x = self.e_fc(c);
            v = self.mk_app(v, x);
        }
        v
    }
    /// The machine on a structure of which one field is wanted: `got` says that the answer is the field, else it is the
    /// weak head form.
    fn e_run_field(&mut self, n: u32, i: u32) -> u32 {
        self.en.want = i;
        self.e_run(n, M_FULL)
    }
    /// As `e_run_field`, but the field stays the closure it is, in `fclo`: what it reads stays in the pool until the
    /// run around this one ends.
    fn e_run_field_clo(&mut self, n: u32, i: u32) -> u32 {
        self.e_deep();
        let (p0, s0, t0) = (self.en.ptop, self.en.sp, self.en.th.len());
        self.en.want = i;
        self.en.wclo = true;
        let r = self.e_run_in(n, M_FULL, s0);
        if !self.en.got || self.en.over {
            self.en.th.truncate(t0);
            self.en.ptop = p0;
        }
        self.en.sp = s0;
        r
    }
    fn e_run_in(&mut self, n0: u32, mut mode: u8, s0: usize) -> u32 {
        let want = std::mem::replace(&mut self.en.want, u32::MAX);
        let wclo = std::mem::replace(&mut self.en.wclo, false);
        self.en.got = false;
        let floor = std::mem::replace(&mut self.en.floor, u32::MAX);
        let mut h = n0;
        // the environment of h: pool[off .. off + len]; it can grow in place while it ends at the pool's top
        let (mut off, mut len, mut ls) = (self.en.ptop, 0u32, 0u32);
        macro_rules! go {
            ($x:expr) => {{
                h = $x;
                off = self.en.ptop;
                len = 0;
                ls = 0;
            }};
        }
        macro_rules! bind {
            ($v:expr) => {{
                if off + len != self.en.ptop {
                    let p = self.en.ptop;
                    self.en.pool.copy_within(off as usize..(off + len) as usize, p as usize);
                    self.en.ptop += len;
                    off = p;
                }
                self.e_push_pool($v);
                len += 1;
            }};
        }
        loop {
            let r = nd(h);
            match r.tag {
                APP => unsafe {
                    // the whole spine on the stack; room is asked once
                    let sp = self.en.sp;
                    if sp + nargs(h) > self.en.stk.len() {
                        limit("too many arguments")
                    }
                    let st = self.en.stk.as_mut_ptr();
                    let mut t = st.add(sp) as *mut __m128i;
                    let pool = self.en.pool.as_ptr();
                    let clo = _mm_setr_epi32(0, off as i32, len as i32, ls as i32);
                    let mut r = r;
                    loop {
                        let x = nd(r.b);
                        let c = if x.range == 0 && (ls == 0 || x.flags & F_LP == 0) {
                            _mm_cvtsi32_si128(r.b as i32)
                        } else if x.tag == BVAR {
                            // read without asking: a variable of a body the machine stands in is one its environment
                            // has
                            #[cfg(any(audit, debug_assertions))]
                            if x.a >= len {
                                limit("AUDIT: the head machine reads a variable its environment does not have")
                            }
                            _mm_cvtsi32_si128(*pool.add((off + len - 1 - x.a) as usize) as i32)
                        } else {
                            _mm_insert_epi32::<0>(clo, r.b as i32)
                        };
                        _mm_storeu_si128(t, c);
                        t = t.add(1);
                        h = r.a;
                        r = nd(h);
                        if r.tag != APP {
                            break;
                        }
                    }
                    self.en.sp = (t as usize - st as usize) / std::mem::size_of::<Clo>();
                },
                LAM => {
                    if self.en.sp == s0 {
                        return self.e_inst(h, off, len, ls, 0);
                    }
                    // one step: every lambda that finds an argument (R9)
                    if self.e_tick() {
                        return n0;
                    }
                    let mut r = r;
                    if off + len != self.en.ptop {
                        let p = self.en.ptop;
                        self.en.pool.copy_within(off as usize..(off + len) as usize, p as usize);
                        self.en.ptop += len;
                        off = p;
                    }
                    unsafe {
                        // as many as there are at most: the pool has room for them
                        if self.en.ptop as usize + (self.en.sp - s0) > self.en.pool.len() {
                            limit("too deep")
                        }
                        let st = self.en.stk.as_ptr();
                        let (mut t, end) = (st.add(self.en.sp), st.add(s0));
                        let q0 = self.en.pool.as_mut_ptr().add(self.en.ptop as usize);
                        let mut q = q0;
                        loop {
                            t = t.sub(1);
                            h = r.b;
                            r = nd(h);
                            let mut v = 0;
                            if r.mask & 1 != 0 {
                                v = (*t).n;
                                if *(&(*t).len as *const u32 as *const u64) != 0 {
                                    self.en.th.push(*t);
                                    v = as_late(&self.en.th)
                                }
                            }
                            *q = v;
                            q = q.add(1);
                            if r.tag != LAM || t == end {
                                break;
                            }
                        }
                        let k = q.offset_from(q0) as u32;
                        len += k;
                        self.en.ptop += k;
                        self.en.sp = t.offset_from(st) as usize;
                    }
                }
                BVAR => {
                    let mut v = self.en.pool[(off + len - 1 - r.a) as usize];
                    if v & LATE != 0 {
                        // a lambda is entered where it stands; anything else is built, once
                        let mut c = self.en.th[late(v)];
                        while c.n & LATE != 0 {
                            c = self.en.th[late(c.n)]
                        }
                        if nd(c.n).tag == LAM && self.en.sp > s0 && (c.len > 0 || c.ls > 0) {
                            h = c.n;
                            off = c.off;
                            len = c.len;
                            ls = c.ls;
                            continue;
                        }
                        v = self.e_thunk(v);
                    }
                    if self.en.sp == s0 {
                        if mode == M_FULL {
                            return self.e_whnf(v);
                        }
                        if mode == M_CORE {
                            return self.e_core(v);
                        }
                    }
                    let v = if nd(v).tag == APP || nd(v).tag == PROJ { self.e_core(v) } else { v };
                    if self.en.over {
                        return n0;
                    }
                    go!(v)
                }
                LET => {
                    if self.e_tick() {
                        return n0;
                    }
                    let v = if nd(r.c).mask & 1 == 0 {
                        0
                    } else {
                        self.en.th.push(Clo { n: r.b, off, len, ls });
                        as_late(&self.en.th)
                    };
                    bind!(v);
                    h = r.c;
                }
                CELL if r.c != 0 => go!(r.c),
                PROJ => {
                    if self.e_tick() {
                        return n0;
                    }
                    let s = self.e_inst(r.c, off, len, ls, 0);
                    if self.en.sp > s0 && mode == M_FULL && is_rec(s) {
                        let m = self.e_met(r, s, s0, want);
                        if m != 0 {
                            return m;
                        }
                    }
                    let mut w = me(s).whnf;
                    if w == 0 {
                        w = s;
                        if e_field(s, r.a, r.b).is_none() {
                            let p = self.mk_proj(r.a, r.b, s);
                            let m = me(p).core;
                            if m != 0 && m != p {
                                if self.en.sp == s0 && mode == M_FULL {
                                    return self.e_whnf(m);
                                }
                                if self.en.sp == s0 && mode == M_CORE {
                                    return m;
                                }
                                go!(m);
                                continue;
                            }
                            // read on by this machine: another field is wanted of the value, or arguments wait for it
                            let on = if self.en.sp == s0 { want != u32::MAX } else { true };
                            let mut x = if on { self.e_run_field_clo(s, r.b) } else { self.e_run_field(s, r.b) };
                            let got = std::mem::replace(&mut self.en.got, false);
                            if self.en.over {
                                return n0;
                            }
                            if got && on {
                                let c = self.en.fclo;
                                if (c.len != 0 || c.ls != 0) && nd(c.n).work >= READ_ON {
                                    // a constructor's application, a definition's, or a lambda: entered where it
                                    // stands, never built
                                    let t = nd(c.n);
                                    let g = nd(t.head);
                                    if if self.en.sp > s0 {
                                        t.tag == LAM
                                    } else {
                                        g.tag == CONST && matches!(inf(g.a).kind, K_CTOR | K_DEF)
                                    } {
                                        h = c.n;
                                        off = c.off;
                                        len = c.len;
                                        ls = c.ls;
                                        continue;
                                    }
                                }
                                x = self.e_fc(c);
                            }
                            if got {
                                if self.en.sp == s0 && mode == M_FULL {
                                    return self.e_whnf(x);
                                }
                                let y = self.e_core(x);
                                if self.en.over {
                                    return n0;
                                }
                                me(p).core = y;
                                if self.en.sp == s0 && mode == M_CORE {
                                    return y;
                                }
                                go!(y);
                                continue;
                            }
                            w = x;
                            me(s).whnf = w;
                        }
                    }
                    let f = if nd(w).tag == STR || nd(w).tag == BYTES {
                        self.e_lit_field(w, r.b)
                    } else {
                        e_field(w, r.a, r.b)
                    };
                    if self.en.over {
                        return n0;
                    }
                    match f {
                        Some(x) => {
                            if self.en.sp == s0 {
                                if mode == M_FULL {
                                    return self.e_whnf(x);
                                }
                                if mode == M_CORE {
                                    return self.e_core(x);
                                }
                            }
                            go!(x)
                        }
                        None => {
                            let p = self.mk_proj(r.a, r.b, s);
                            return self.e_rebuild(p, s0);
                        }
                    }
                }
                CONST => {
                    let i = inf(r.a);
                    let k = self.en.sp - s0;
                    match i.kind {
                        K_DEF => {
                            if i.op != 0 && mode != M_STEP {
                                if mode != M_FULL {
                                    return self.e_rebuild(h, s0);
                                }
                                match self.e_nat_try(i.op, k) {
                                    Some(STUCK) => return self.e_rebuild(h, s0),
                                    Some(x) => {
                                        if self.en.sp == s0 {
                                            return self.e_whnf(x);
                                        }
                                        go!(x);
                                        continue;
                                    }
                                    None => {}
                                }
                                if self.en.over {
                                    return n0;
                                }
                                if (i.op == O_SUB || i.op == O_BLE || i.op == O_BEQ) && k == 2 && self.e_nat_stuck(i.op)
                                {
                                    return self.e_rebuild(h, s0);
                                }
                                if self.en.over {
                                    return n0;
                                }
                            }
                            if mode == M_CORE && i.height <= floor {
                                let c = self.e_inst(h, off, len, ls, 0);
                                return self.e_rebuild(c, s0);
                            }
                            if mode == M_STEP {
                                mode = M_CORE
                            }
                            if self.e_tick() {
                                return n0;
                            }
                            ls = self.e_const_sub(h, i, ls);
                            h = i.value;
                            off = self.en.ptop;
                            len = 0;
                            // a projection function `fun .. s => s.i`: its last argument is all it reads
                            if i.seen & S_LOOK == 0 {
                                look_def_slow(r.a)
                            }
                            let i = inf(r.a);
                            let l = i.nlam as usize;
                            if l != 0 && l != crate::info::NLAM_MAX as usize && k >= l {
                                let b = nd(i.body);
                                if b.tag == PROJ && nd(b.c).tag == BVAR && nd(b.c).a == 0 {
                                    self.en.sp -= l;
                                    let c = self.en.stk[self.en.sp];
                                    let v = if c.len == 0 && c.ls == 0 {
                                        c.n
                                    } else {
                                        self.en.th.push(c);
                                        as_late(&self.en.th)
                                    };
                                    self.e_push_pool(v);
                                    len = 1;
                                    h = i.body;
                                }
                            }
                        }
                        K_REC => {
                            if self.e_iota(i, k) {
                                if self.e_tick() {
                                    return n0;
                                }
                                ls = self.e_const_sub(h, i, ls);
                                h = self.en.last_rule;
                                off = self.en.ptop;
                                len = 0;
                            } else {
                                if self.en.over {
                                    return n0;
                                }
                                let c = self.e_inst(h, off, len, ls, 0);
                                return self.e_rebuild(c, s0);
                            }
                        }
                        K_LIFT | K_QIND => {
                            // Quot.lift α r β f h q, Quot.ind α r β h q: the function is argument 3
                            let q = if i.kind == K_LIFT { 5 } else { 4 };
                            if k > q {
                                let m = self.e_fc_at(self.en.sp - 1 - q);
                                let w = self.e_whnf(m);
                                if self.en.over {
                                    return n0;
                                }
                                let hr = nd(nd(w).head);
                                if nd(w).tag == APP && nargs(w) == 3 && hr.tag == CONST && inf(hr.a).kind == K_QMK {
                                    if self.e_tick() {
                                        return n0;
                                    }
                                    let f = self.e_fc_at(self.en.sp - 1 - 3);
                                    self.en.sp -= q;
                                    let at = self.en.sp - 1;
                                    self.en.stk[at] = built(nd(w).b);
                                    go!(f);
                                    continue;
                                }
                            }
                            let c = self.e_inst(h, off, len, ls, 0);
                            return self.e_rebuild(c, s0);
                        }
                        K_CTOR if r.a == self.en.k.succ_name && mode == M_FULL && k == 1 => {
                            let mut x = self.e_fc_at(self.en.sp - 1);
                            if nd(x).tag != NAT && nd(x).cell == 0 {
                                x = self.e_whnf(x)
                            }
                            if self.en.over {
                                return n0;
                            }
                            if let Some(v) = self.e_numeral(x) {
                                self.en.sp -= 1;
                                return self.mk_nat(v.add(&Nat::from_u64(1)));
                            }
                            return self.e_rebuild(h, s0);
                        }
                        K_CTOR if want != u32::MAX && k == i.np as usize + i.nf as usize && want < i.nf as u32 => {
                            let at = self.en.sp - 1 - i.np as usize - want as usize;
                            if wclo {
                                self.en.fclo = self.en.stk[at];
                                self.en.got = true;
                                return n0;
                            }
                            let x = self.e_fc_at(at);
                            self.en.got = true;
                            return x;
                        }
                        _ => {
                            let c = self.e_inst(h, off, len, ls, 0);
                            let x = self.e_rebuild(c, s0);
                            self.en.got = false;
                            return x;
                        }
                    }
                }
                _ => {
                    let c = self.e_inst(h, off, len, ls, 0);
                    return self.e_rebuild(c, s0);
                }
            }
        }
    }
    /// The step of a structural recursion: field r of a recursor's application s for the arguments on the stack over
    /// s0. When all of them are nodes, this one application is everything the machine holds, so its weak head form is
    /// the answer: given when it is known, else the application is noted in `met` and gets the answer when the run is
    /// over. 0: go on.
    #[inline(never)]
    fn e_met(&mut self, r: &Rec, s: u32, s0: usize, want: u32) -> u32 {
        if want != u32::MAX {
            return 0;
        }
        for i in s0..self.en.sp {
            let c = self.en.stk[i];
            if c.len != 0 || c.ls != 0 || c.n & LATE != 0 {
                return 0;
            }
        }
        let mut q = self.mk_proj(r.a, r.b, s);
        for i in (s0..self.en.sp).rev() {
            let c = self.en.stk[i];
            q = self.mk_app(q, c.n)
        }
        // the audit build goes on when the answer is known and compares the two at the end
        let m = if asks!(self) { 0 } else { me(q).whnf };
        if m == 0 {
            self.en.met.push(q)
        }
        m
    }
    /// A recursor with k arguments on the stack. True: a rule fires, `last_rule` is its right side and the stack holds
    /// its arguments.
    fn e_iota(&mut self, i: &Info, k: usize) -> bool {
        let pm = i.np as usize + i.nm as usize; // parameters, motives, minors
        let mj = pm + i.ni as usize;
        if k <= mj || i.nrules == 0 {
            return false;
        }
        let m = self.e_fc_at(self.en.sp - 1 - mj);
        let ind = inf(i.ind);
        let base = self.en.sp - 1 - mj;
        let mut w = 0;
        if i.flags & I_K != 0 && i.nrules == 1 {
            w = self.e_k_major(m, i.ind);
            if self.en.over {
                return false;
            }
        }
        if w == 0 && ind.flags & I_ETA != 0 && i.nrules == 1 && !is_ctor_app(m) && self.e_can_be_prop(i.ind) {
            // a proof is taken apart as it is: reducing it may not end
            let p = self.e_is_proof(m);
            if self.en.over {
                return false;
            }
            if p {
                return self.e_eta_major(i, m, base, mj, pm);
            }
        }
        if w == 0 {
            w = self.e_whnf(m)
        }
        if self.en.over {
            return false;
        }
        if nd(w).tag != APP && nd(w).tag != CONST {
            if let Some(v) = self.e_numeral(w) {
                if i.ind != self.en.k.nat_name {
                    return false;
                }
                let zero = v.is_zero();
                let name = if zero { self.en.k.zero_name } else { self.en.k.succ_name };
                let Some(nf) = self.e_rule_for(i, name) else { return false };
                self.e_shift(base, mj, pm, nf);
                if !zero {
                    if nf != 1 {
                        self.e_dead("a recursor of Nat with a strange rule");
                        return false;
                    }
                    let p = self.mk_nat(v.sub(&Nat::from_u64(1)));
                    self.en.stk[base] = built(p);
                }
                return true;
            }
            if nd(w).tag == STR || nd(w).tag == BYTES {
                match self.lit_to_ctor(w) {
                    Ok(Some(c)) => w = c,
                    _ => {
                        self.e_dead("a literal without its type");
                        return false;
                    }
                }
            }
        }
        let r = nd(w);
        let h = nd(r.head);
        if h.tag == CONST && inf(h.a).kind == K_CTOR {
            let c = inf(h.a);
            if c.ind != i.ind || nargs(w) != c.np as usize + c.nf as usize {
                return false;
            }
            let Some(nf) = self.e_rule_for(i, h.a) else { return false };
            if nf != c.nf as usize {
                self.e_dead("a rule with a wrong number of fields");
                return false;
            }
            self.e_shift(base, mj, pm, nf);
            let mut x = w;
            for j in 0..nf {
                let xr = nd(x);
                self.en.stk[base + j] = built(xr.b);
                x = xr.a;
            }
            return true;
        }
        if ind.flags & I_ETA != 0 && i.nrules == 1 {
            return self.e_eta_major(i, w, base, mj, pm);
        }
        false
    }
    /// The rule of constructor `ctor` becomes `last_rule`; the answer is its number of fields.
    fn e_rule_for(&mut self, i: &Info, ctor: u32) -> Option<usize> {
        let rs = &self.env.rules[i.rules as usize..i.rules as usize + i.nrules as usize];
        let c = inf(ctor).cidx as usize;
        let ru = match rs.get(c) {
            Some(x) if x[0] == ctor => *x,
            _ => *rs.iter().find(|x| x[0] == ctor)?,
        };
        self.en.last_rule = ru[2];
        Some(ru[1] as usize)
    }
    /// The major m of a type with eta counts as its constructor applied to the projections of m.
    fn e_eta_major(&mut self, i: &Info, m: u32, base: usize, mj: usize, pm: usize) -> bool {
        let ctor = self.env.rules[i.rules as usize][0];
        let nf = inf(ctor).nf as usize;
        match self.e_rule_for(i, ctor) {
            Some(x) if x == nf => {}
            _ => return false,
        }
        self.e_shift(base, mj, pm, nf);
        for j in 0..nf {
            let v = self.mk_proj(i.ind, j as u32, m);
            self.en.stk[base + nf - 1 - j] = built(v);
        }
        true
    }
    /// Is there an assignment of levels that puts this inductive type into Prop?
    fn e_can_be_prop(&mut self, ind: u32) -> bool {
        match self.env.induct(ind) {
            Some(t) => {
                let l = t.level;
                self.e_zk(l) != 2
            }
            None => false,
        }
    }
    /// Indices and major at stk[base ..] make room for nf fields below the parameters, motives and minors.
    #[inline(always)]
    fn e_shift(&mut self, base: usize, mj: usize, pm: usize, nf: usize) {
        let from = base + (mj + 1 - pm);
        let to = base + nf;
        if from != to {
            self.en.stk.copy_within(from..from + pm, to)
        }
        self.en.sp = to + pm;
    }
    /// K: the constructor without fields when the type of m says that m is one; 0 when not.
    fn e_k_major(&mut self, m: u32, ind: u32) -> u32 {
        // m may already be the constructor
        if is_ctor_app(m) {
            return m;
        }
        let t = self.e_type(m);
        if self.en.over {
            return 0;
        }
        let t = self.e_whnf(t);
        if self.en.over {
            return 0;
        }
        let h = nd(nd(t).head);
        if h.tag != CONST || h.a != ind || inf(ind).kind != K_IND {
            return 0;
        }
        let ctor = inf(ind).ind;
        let (np, k) = (inf(ctor).np as usize, nargs(t));
        if ctor == 0 || inf(ctor).nf != 0 || k < np {
            return 0;
        }
        let mut c = self.mk_const(ctor, h.b);
        for j in 0..np {
            c = self.mk_app(c, e_arg(t, k, j))
        }
        let ct = self.e_type(c);
        if self.en.over {
            return 0;
        }
        if ct == t || self.e_conv(ct, t) {
            c
        } else {
            0
        }
    }

    // ------------------------------------------------------------------------------------------ literals
    /// The value of a literal or of `Nat.zero`.
    #[inline(always)]
    pub(crate) fn e_numeral(&self, n: u32) -> Option<Rc<Nat>> {
        if nd(n).tag == NAT {
            return Some(self.ex.natval(n));
        }
        if self.e_is_const(n, self.en.k.zero_name) {
            return Some(Rc::new(Nat::from_u64(0)));
        }
        None
    }
    /// Field i of a string or byte array literal.
    fn e_lit_field(&mut self, w: u32, i: u32) -> Option<u32> {
        match self.reduce_proj(i, w) {
            Ok(x) => x,
            Err(_) => {
                self.e_dead("a literal that cannot be taken apart");
                None
            }
        }
    }
    #[inline(always)]
    pub(crate) fn e_is0(&self, n: u32) -> bool {
        let r = nd(n);
        r.tag == NAT && r.a | r.b | r.c == 0 || self.e_is_const(n, self.en.k.zero_name)
    }
    /// Nested differences with literals: base and what is taken away; successors of the base are used up first.
    pub(crate) fn e_sub_norm(&mut self, n: u32) -> (u32, u128) {
        let (mut x, mut k) = (n, 0u128);
        loop {
            let r = nd(x);
            if r.tag != APP || r.nargs != 2 || !self.e_is_const(r.head, self.en.k.sub_name) {
                let (bx, o) = self.e_offset(x);
                let m = o.min(k);
                if bx == 0 && m == o {
                    return (self.mk_nat64(0), 0);
                }
                if m == 0 {
                    return (x, k);
                }
                k -= m;
                let y = self.e_plus(bx, o - m);
                x = self.e_whnf(y);
                if k == 0 || self.en.over {
                    return (x, k);
                }
                continue;
            }
            let y = self.e_whnf(r.b);
            if self.en.over || nd(y).tag != NAT {
                return (x, k);
            }
            match self.e_lit128(y) {
                Some(v) if v >> 100 == 0 && k >> 100 == 0 => k += v,
                _ => return (x, k),
            }
            x = self.e_whnf(nd(r.a).b);
            if self.en.over {
                return (x, k);
            }
        }
    }
    fn e_ctorlike(&mut self, a: u32) -> bool {
        let w = self.e_whnf(a);
        let r = nd(w);
        let h = nd(r.head);
        r.tag == NAT || h.tag == CONST && inf(h.a).kind == K_CTOR
    }
    /// An argument the operation has to look at is stuck: no unfolding leads to a constructor.
    fn e_nat_stuck(&mut self, op: u8) -> bool {
        let (a, b) = (self.e_fc_at(self.en.sp - 1), self.e_fc_at(self.en.sp - 2));
        if op == O_SUB {
            let b = self.e_whnf(b);
            return nd(b).tag == NAT && !self.e_is0(b) && !self.e_ctorlike(a);
        }
        // ble and beq look at the first argument, then at the second
        !self.e_ctorlike(a) || !self.e_ctorlike(b)
    }
    /// Native arithmetic on the k arguments on the stack. The result replaces them; `STUCK`: they stay.
    fn e_nat_try(&mut self, op: u8, k: usize) -> Option<u32> {
        let ar = if op == O_SIZE || op == O_SUCC { 1 } else { 2 };
        if k < ar {
            return None;
        }
        let x = self.e_fc_at(self.en.sp - 1);
        let y = if ar == 2 { self.e_fc_at(self.en.sp - 2) } else { 0 };
        let r = self.e_nat_op(op, x, y)?;
        if r != STUCK {
            self.en.sp -= ar
        }
        Some(r)
    }
    /// n as base + offset: the visible successors and additions of a literal. Base 0: n is the literal itself.
    pub(crate) fn e_offset(&self, n: u32) -> (u32, u128) {
        let (mut x, mut k) = (n, 0u128);
        loop {
            let r = nd(x);
            if r.tag == NAT {
                return match self.e_lit128(x) {
                    Some(v) => (0, k + v),
                    None => (x, k),
                };
            }
            if self.e_is_const(x, self.en.k.zero_name) {
                return (0, k);
            }
            if r.tag != APP || k >> 125 != 0 {
                return (x, k);
            }
            if self.e_is_const(r.a, self.en.k.succ_name) {
                k += 1;
                x = r.b;
                continue;
            }
            if r.nargs == 2 && nd(r.b).tag == NAT && self.e_is_const(r.head, self.en.k.add_name) {
                if let Some(v) = self.e_lit128(r.b) {
                    k += v;
                    x = nd(r.a).b;
                    continue;
                }
            }
            return (x, k);
        }
    }
    #[inline(always)]
    fn e_lit128(&self, n: u32) -> Option<u128> {
        let r = nd(n);
        if r.c == 0 {
            return Some((r.a as u64 | (r.b as u64) << 32) as u128);
        }
        let v = &self.ex.bigs[r.a as usize];
        if v.bits() > 125 {
            return None;
        }
        let hi = v.shr(64).to_u64()?;
        let lo = v.sub(&Nat::from_u64(hi).shl(64)).to_u64()?;
        Some((hi as u128) << 64 | lo as u128)
    }
    /// base + offset as a node.
    pub(crate) fn e_plus(&mut self, x: u32, k: u128) -> u32 {
        if k == 0 && x != 0 {
            return x;
        }
        let l = if k >> 64 == 0 {
            self.mk_nat64(k as u64)
        } else {
            self.mk_nat(Nat::from_u64((k >> 64) as u64).shl(64).add(&Nat::from_u64(k as u64)))
        };
        if x == 0 {
            return l;
        }
        self.e_add_lit(x, l)
    }
    /// `x + l` for a literal l that is not 0: spelled with `Nat.add` when that is verified, else with successors (then
    /// l is small).
    pub(crate) fn e_add_lit(&mut self, x: u32, l: u32) -> u32 {
        if self.en.k.add_name != NO_NAME {
            let f = self.mk_const(self.en.k.add_name, 0);
            let f = self.mk_app(f, x);
            return self.mk_app(f, l);
        }
        match Exprs::small(nd(l)) {
            Some(v) if v <= 1 << 16 => (0..v).fold(x, |x, _| self.mk_app(self.en.k.succ, x)),
            _ => {
                self.e_dead("a large offset before Nat.add is known");
                x
            }
        }
    }
    /// The operation on two terms: a literal, a boolean, or a smaller term with the common successors gone. None: it
    /// does not apply.
    pub(crate) fn e_nat_op(&mut self, op: u8, x: u32, y: u32) -> Option<u32> {
        self.e_deep();
        if op == O_SUCC {
            let w = self.e_whnf(x);
            if self.en.over {
                return None;
            }
            let v = self.e_numeral(w)?;
            return Some(self.mk_nat(v.add(&Nat::from_u64(1))));
        }
        if op == O_SIZE || op == O_GET {
            let w = self.e_whnf(x);
            if self.en.over || nd(w).tag != BYTES {
                return None;
            }
            if op == O_SIZE {
                return Some(self.mk_nat64(self.ex.bytes(nd(w).a).len() as u64));
            }
            let j = self.e_whnf(y);
            if self.en.over {
                return None;
            }
            let j = self.e_numeral(j)?;
            let b = self.ex.bytes(nd(w).a);
            let v = j.to_u64().and_then(|j| b.get(j as usize).copied()).unwrap_or(0);
            return Some(self.mk_nat64(v as u64));
        }
        let mut wy = self.e_whnf(y);
        if self.en.over {
            return None;
        }
        if nd(wy).tag != NAT && self.e_is0(wy) {
            wy = self.mk_nat64(0)
        }
        if nd(wy).tag != NAT && op != O_BLE && op != O_BEQ {
            return None;
        }
        let mut wx = self.e_whnf(x);
        if self.en.over {
            return None;
        }
        if nd(wx).tag != NAT && self.e_is0(wx) {
            wx = self.mk_nat64(0)
        }
        if nd(wx).tag != NAT || nd(wy).tag != NAT {
            if op == O_ADD && !self.e_is0(wy) {
                // x + (k + 1) is the successor of x + k
                let v = self.ex.natval(wy).sub(&Nat::from_u64(1));
                let p = self.mk_nat(v);
                let a = if self.e_is0(p) { x } else { self.e_add_lit(x, p) };
                let s = self.mk_app(self.en.k.succ, a);
                // x is no number, so neither is this: nobody has to look below the successor, which for a closed x
                // would go k deep
                if !self.en.over {
                    me(s).whnf = s
                }
                return Some(s);
            }
            if op == O_BLE || op == O_BEQ || op == O_SUB {
                // (a + m) op (b + m): the common successors go at once
                let ((bx, kx), (by, ky)) = (self.e_offset(wx), self.e_offset(wy));
                let m = kx.min(ky);
                if op == O_BLE && bx == 0 && kx == m {
                    return Some(self.en.k.tru);
                }
                if op == O_BLE && by == 0 && ky == m && kx > m {
                    return Some(self.en.k.fals);
                }
                if op == O_BEQ && kx != ky && (bx == 0 && kx == m || by == 0 && ky == m) {
                    return Some(self.en.k.fals);
                }
                if m == 0 {
                    return None;
                }
                let (u, v) = (self.e_plus(bx, kx - m), self.e_plus(by, ky - m));
                let name = match op {
                    O_BLE => crate::prelude::Op::Ble,
                    O_BEQ => crate::prelude::Op::Beq,
                    _ => crate::prelude::Op::Sub,
                };
                let name = self.e_op_name(name)?;
                let f = self.mk_const(name, 0);
                let f = self.mk_app(f, u);
                return Some(self.mk_app(f, v));
            }
            return None;
        }
        if let (Some(a), Some(b)) = (Exprs::small(nd(wx)), Exprs::small(nd(wy))) {
            let v = match op {
                O_ADD => a.checked_add(b),
                O_SUB => Some(a.saturating_sub(b)),
                O_MUL => a.checked_mul(b),
                O_DIV => Some(if b == 0 { 0 } else { a / b }),
                O_MOD => Some(if b == 0 { a } else { a % b }),
                O_BEQ => return Some(if a == b { self.en.k.tru } else { self.en.k.fals }),
                O_BLE => return Some(if a <= b { self.en.k.tru } else { self.en.k.fals }),
                O_LAND => Some(a & b),
                O_LOR => Some(a | b),
                O_XOR => Some(a ^ b),
                O_SHR => Some(if b > 63 { 0 } else { a >> b }),
                O_SHL if b < 64 && a.leading_zeros() as u64 > b => Some(a << b),
                O_POW if b < 64 => a.checked_pow(b as u32),
                O_GCD => {
                    let (mut a, mut b) = (a, b);
                    while b != 0 {
                        (a, b) = (b, a % b)
                    }
                    Some(a)
                }
                _ => None,
            };
            if let Some(v) = v {
                return Some(self.mk_nat64(v));
            }
        }
        let (a, b) = (self.ex.natval(wx), self.ex.natval(wy));
        let v = match op {
            O_ADD => a.add(&b),
            O_SUB => a.sub(&b),
            O_MUL => a.mul(&b),
            O_DIV => a.div_mod(&b).0,
            O_MOD => a.div_mod(&b).1,
            O_GCD => a.gcd(&b),
            O_LAND => a.and(&b),
            O_LOR => a.or(&b),
            O_XOR => a.xor(&b),
            O_BEQ => return Some(if a == b { self.en.k.tru } else { self.en.k.fals }),
            O_BLE => {
                return Some(if (*a).cmp(&b) != std::cmp::Ordering::Greater { self.en.k.tru } else { self.en.k.fals })
            }
            O_SHL if a.is_zero() => Nat::from_u64(0),
            O_SHL => match b.to_u64() {
                Some(s) if s <= BIG_SHIFT => a.shl(s),
                _ => return Some(STUCK),
            },
            O_SHR => match b.to_u64() {
                Some(s) if s < a.bits() => a.shr(s),
                _ => Nat::from_u64(0),
            },
            O_POW => match a.kernel_pow(&b) {
                Some(value) => value,
                None => return Some(STUCK),
            },
            _ => return None,
        };
        Some(self.mk_nat(v))
    }
    fn e_op_name(&self, op: crate::prelude::Op) -> Option<u32> {
        self.pre.ops.iter().find(|(_, &o)| o == op).map(|(&n, _)| n)
    }
}
#[inline(always)]
fn is_rec(n: u32) -> bool {
    let h = nd(nd(n).head);
    h.tag == CONST && inf(h.a).kind == K_REC
}
/// An application of a constructor to all its arguments.
#[inline(always)]
pub(crate) fn is_ctor_app(n: u32) -> bool {
    let r = nd(n);
    let h = nd(r.head);
    h.tag == CONST && inf(h.a).kind == K_CTOR && nargs(n) == inf(h.a).np as usize + inf(h.a).nf as usize
}
