//! Engine: the head machine. It runs on one node without loose variables: a spine on a stack, arguments built only when
//! somebody reads them.
use crate::engine::*;
use crate::engine_inst::*;
use crate::engine_walk::look_def_slow;
use crate::heap::*;
use crate::info::*;
use crate::kernel::*;
use crate::nat::Nat;
use crate::native::Long;
use std::arch::x86_64::*;
use std::rc::Rc;

/// Without unfolding constants; everything; one unfolding of the head constant, then as the first.
pub(crate) const M_CORE: u8 = 0;
pub(crate) const M_FULL: u8 = 1;
/// A field of this much work is read on as the closure it is; a smaller one is built, which costs little and is
/// remembered. (tiny: all of them, for the small tests)
const READ_ON: u8 = if cfg!(tiny) { 0 } else { 24 };
pub(crate) const M_STEP: u8 = 2;
/// The first four bytes of `Info` (kind, op, flags, seen) as one word: what `const_arm!` asks of a definition that it opens
/// in one step. The bytes op and flags are zero there, and `seen` has S_LOOK and S_OPEN.
const OPENS: u32 = 0xff_ffff | ((S_LOOK | S_OPEN) as u32) << 24;
const _: () = assert!(
    std::mem::offset_of!(Info, kind) == 0
        && std::mem::offset_of!(Info, op) == 1
        && std::mem::offset_of!(Info, flags) == 2
        && std::mem::offset_of!(Info, seen) == 3
);
/// A definition of fewer lambdas is opened in one step: a mask of its body is exact, and `nlam` is their number.
pub(crate) const OPEN: usize = {
    let (m, n) = (MASK_BITS as usize, crate::info::NLAM_MAX as usize);
    if m < n {
        m
    } else {
        n
    }
};
/// The answer of a power or shift that is not computed (native.rs): it neither reduces nor unfolds.
pub const STUCK: u32 = 0;

/// Masks by the number of entries bound at once (0..=8): lane i is -1 when i < n.
static BIND_MASK: [[i32; 8]; 9] = {
    let mut t = [[0i32; 8]; 9];
    let mut n = 0;
    while n <= 8 {
        let mut i = 0;
        while i < 8 {
            t[n][i] = if i < n { -1 } else { 0 };
            i += 1;
        }
        n += 1;
    }
    t
};
/// Indices (in words) of n stack entries in the reversed order the environment wants: entry n - 1 - i of the round.
static BIND_IDX: [[i32; 8]; 9] = {
    let mut t = [[0i32; 8]; 9];
    let mut n = 1;
    while n <= 8 {
        let mut i = 0;
        while i < 8 {
            t[n][i] = if i < n { 4 * (n as i32 - 1 - i as i32) } else { 0 };
            i += 1;
        }
        n += 1;
    }
    t
};
/// Is b what stands under the first l lambdas of the value v, and does it begin with none?
#[cfg(audit)]
fn judge_open(v: u32, b: u32, l: usize) {
    let mut n = v;
    for _ in 0..l {
        if nd(n).tag != LAM {
            limit("AUDIT: a definition opened under more lambdas than it has")
        }
        n = nd(n).b
    }
    if n != b || nd(n).tag == LAM || nd(v).range != 0 {
        limit("AUDIT: a definition opened at another body")
    }
}
#[inline(always)]
fn built(n: u32) -> Clo {
    Clo { n, off: 0, len: 0, ls: 0 }
}

/// Gather three vectors of eight words at `base + idx*4` (the n words, len and ls of the entries): the mask is
/// all ones and is destroyed; lanes past n read entry 0 and are masked off by the caller.
#[inline(always)]
unsafe fn gather3(base: *const i32, idx: __m256i, i2: __m256i, i3: __m256i) -> (__m256i, __m256i, __m256i) {
    let a: __m256i;
    let b: __m256i;
    let c: __m256i;
    let mut m = _mm256_set1_epi32(-1);
    std::arch::asm!(
        "vpgatherdd {a}, [{base} + {idx}*4], {m}",
        "vpcmpeqd {m}, {m}, {m}",
        "vpgatherdd {b}, [{base} + {i2}*4], {m}",
        "vpcmpeqd {m}, {m}, {m}",
        "vpgatherdd {c}, [{base} + {i3}*4], {m}",
        a = out(ymm_reg) a,
        b = out(ymm_reg) b,
        c = out(ymm_reg) c,
        m = inout(ymm_reg) m => _,
        base = in(reg) base,
        idx = in(ymm_reg) idx,
        i2 = in(ymm_reg) i2,
        i3 = in(ymm_reg) i3,
        options(nostack, readonly),
    );
    (a, b, c)
}

/// The n <= 8 stack entries at t become the entries q, q - 1, .. of an environment: the one at place v goes to q - v, and
/// when it is no node of its own and `used` has bit v, it goes to `th` and a late id stands for it. Entries that `used`
/// does not name are read by nobody: they hold the entry's `n`, whatever that is.
#[inline(always)]
unsafe fn bind8(k: &mut Kernel, t: *const Clo, q: *mut u32, n: usize, used: u64) {
    let mask = _mm256_loadu_si256(BIND_MASK[n].as_ptr() as *const __m256i);
    let idx = _mm256_loadu_si256(BIND_IDX[n].as_ptr() as *const __m256i);
    // lanes past n have index 0: they read entry 0 and are masked off below
    let (nv, lv, sv) = gather3(
        t as *const i32,
        idx,
        _mm256_add_epi32(idx, _mm256_set1_epi32(2)),
        _mm256_add_epi32(idx, _mm256_set1_epi32(3)),
    );
    let both = _mm256_and_si256(_mm256_or_si256(lv, sv), mask);
    _mm256_maskstore_epi32(q.sub(n - 1) as *mut i32, mask, nv);
    if _mm256_testz_si256(both, both) == 0 {
        let z = _mm256_cmpeq_epi32(both, _mm256_setzero_si256());
        let mut cm = !(_mm256_movemask_ps(_mm256_castsi256_ps(z)) as u32) & 0xff;
        while cm != 0 {
            let i = cm.trailing_zeros() as usize;
            cm &= cm - 1;
            if (used >> (n - 1 - i)) & 1 != 0 {
                let c = &*t.add(n - 1 - i);
                k.en.th.push(*c);
                *q.sub(n - 1 - i) = as_late(&k.en.th);
            }
        }
    }
}
/// The same for any number of arguments, eight a round.
#[cold]
#[inline(never)]
unsafe fn bind_more(k: *mut Kernel, mut t: *const Clo, mut q: *mut u32, l: usize, mut used: u64) {
    let k = the_kernel(k);
    let mut left = l;
    while left > 0 {
        let n = left.min(8);
        bind8(k, t, q, n, used);
        t = t.add(n);
        q = q.sub(n);
        used = if n < 8 { 0 } else { used >> 8 };
        left -= n
    }
}
/// Every argument the body reads is bound to the entry of its place; the others are made unreadable.
#[cfg(audit)]
unsafe fn judge_bound(k: &Kernel, t: *const Clo, q: *mut u32, l: usize, used: u64) {
    for v in 0..l {
        let (c, x) = (*t.add(v), *q.sub(v));
        if used >> v & 1 == 0 {
            *q.sub(v) = u32::MAX
        } else if !if Clo::len_ls(&c) == 0 {
            x == c.n
        } else {
            let d = k.en.th[late(x)];
            x & LATE != 0 && (d.n, d.off, d.len, d.ls) == (c.n, c.off, c.len, c.ls)
        } {
            limit("AUDIT: an argument is bound in another one's place")
        }
    }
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
    /// The argument at place i of the stack, built. `i` is below `sp` (the callers ask for an argument of the spine).
    #[inline(always)]
    fn e_fc_at(&mut self, i: usize) -> u32 {
        let c = unsafe { *self.en.stk.get_unchecked(i) };
        if c.len == 0 && c.ls == 0 && c.n & LATE == 0 {
            return c.n;
        }
        let v = self.e_fc(c);
        unsafe { *self.en.stk.get_unchecked_mut(i) = built(v) };
        v
    }
    /// Weak head form without unfolding constants (majors and projected structures are reduced fully).
    #[inline(always)]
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
        let x = self.e_run_door::<M_CORE>(n);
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
        let x = self.e_run_door::<M_FULL>(n);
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
        let i = (n.wrapping_mul(0x9E3779B1) ^ floor.wrapping_mul(0x85EBCA77)) as usize >> (32 - SCB);
        let e = self.en.sc[i];
        if e[0] == n && e[1] == floor {
            return e[2];
        }
        self.en.floor = floor;
        let x = self.e_run_door::<M_STEP>(n);
        if !self.en.over {
            self.en.sc[i] = [n, floor, x]
        }
        x
    }
    fn e_rebuild(&mut self, h: u32, s0: usize) -> u32 {
        let mut v = h;
        let mut sp = self.en.sp;
        let stk = self.en.stk.as_mut_ptr();
        while sp > s0 {
            sp -= 1;
            let c = unsafe { *stk.add(sp) };
            let x = if c.len == 0 && c.ls == 0 && c.n & LATE == 0 {
                c.n
            } else {
                self.en.sp = sp;
                self.e_fc(c)
            };
            v = self.ex.app_here(v, x);
        }
        self.en.sp = s0;
        v
    }
    #[inline(always)]
    fn e_pc(x: u32, i: u32) -> usize {
        (x.wrapping_mul(0x9E3779B1) ^ i.wrapping_mul(0x85EBCA77)) as usize >> (32 - PCB)
    }
    /// The core form of field i of x (structure s), 0 when it is not known. A slot that holds another key stays: then
    /// the node of the projection has the memo.
    #[inline(always)]
    fn e_core_of(&mut self, x: u32, s: u32, i: u32) -> u32 {
        let e = self.en.pc[Self::e_pc(x, i)];
        if e[0] == x && e[1] == s && e[2] == i {
            #[cfg(audit)]
            self.e_judge_field("the table of projections", x, s, i, e[3]);
            return e[3];
        }
        if e[0] == 0 {
            return 0;
        }
        let p = self.mk_proj(s, i, x);
        let m = me(p).core;
        if m == p {
            0
        } else {
            m
        }
    }
    #[inline(always)]
    fn e_core_is(&mut self, x: u32, s: u32, i: u32, y: u32) {
        let at = Self::e_pc(x, i);
        let e = self.en.pc[at];
        if e[0] == 0 || e[0] == x && e[1] == s && e[2] == i {
            self.en.pc[at] = [x, s, i, y]
        } else {
            let p = self.mk_proj(s, i, x);
            me(p).core = y
        }
    }
    /// Audit build: y is field i of x.
    #[cfg(audit)]
    fn e_judge_field(&mut self, who: &str, x: u32, s: u32, i: u32, y: u32) {
        let p = self.mk_proj(s, i, x);
        self.audit_nodes(who, p, y)
    }
    /// The nodes that a search for field i (structure s) went on to, those over t1: y is this field of each of them.
    /// Each was met with nothing on the stack and all definitions open, so the search began anew there.
    #[inline(never)]
    fn e_passed_field(&mut self, t1: usize, s: u32, i: u32, y: u32) {
        while self.en.passed.len() > t1 {
            let q = self.en.passed.pop().unwrap();
            #[cfg(audit)]
            self.e_judge_field("a note of a search", q, s, i, y);
            self.e_core_is(q, s, i, y)
        }
    }
    /// The same where the search ended without the field: w is the weak head form of each of them.
    #[inline(never)]
    fn e_passed_whnf(&mut self, t1: usize, w: u32) {
        while self.en.passed.len() > t1 {
            let q = self.en.passed.pop().unwrap();
            self.audit_nodes("a note of a search in vain", q, w);
            me(q).whnf = w
        }
    }
    /// The machine on a term of which one field (i of structure s) is wanted: `got` says that the answer is the field,
    /// else it is the weak head form. Its notes in `passed` belong to the caller, who empties the list down to where it
    /// was before.
    fn e_run_field(&mut self, n: u32, s: u32, i: u32) -> u32 {
        self.en.want = i;
        self.en.wname = s;
        self.e_run_door_wish(n)
    }
    /// As `e_run_field`, but the field stays the closure it is, in `fclo`: what it reads stays in the pool until the
    /// run around this one ends.
    fn e_run_field_clo(&mut self, n: u32, s: u32, i: u32) -> u32 {
        self.e_deep();
        let (p0, s0, t0) = (self.en.ptop, self.en.sp, self.en.th.len());
        self.en.want = i;
        self.en.wname = s;
        self.en.wclo = true;
        let q0 = self.en.passed.len();
        let r = self.e_run_in::<M_FULL, true>(n, s0);
        if self.en.over {
            self.en.passed.truncate(q0)
        }
        if !self.en.got || self.en.over {
            self.en.th.truncate(t0);
            self.en.ptop = p0;
        }
        self.en.sp = s0;
        r
    }
    // never put into its caller, which holds `self`: see `the_kernel`
    // M: the question (M_CORE, M_FULL, M_STEP); WISH: a field is wanted. At compile time, so that a run reads and
    // resets only the fields its question can meet set: `want`, `wclo`, `wname`, `got` only under a wish; `floor`
    // only for a step (core and whole see u32::MAX, so their floor tests fold away).
    #[inline(never)]
    pub(crate) fn e_run_in<const M: u8, const WISH: bool>(&mut self, n0: u32, s0: usize) -> u32 {
        // the kernel by its address: every field is a constant place
        let this = the_kernel(self);
        let want = if WISH { std::mem::replace(&mut this.en.want, u32::MAX) } else { u32::MAX };
        let wclo = if WISH { std::mem::replace(&mut this.en.wclo, false) } else { false };
        let wname = if WISH { this.en.wname } else { 0 }; // says something only while a field is wanted
        if WISH {
            this.en.got = false;
        }
        let floor = if M == M_STEP { std::mem::replace(&mut this.en.floor, u32::MAX) } else { u32::MAX };
        let mut mode = M;
        let mut h = n0;
        // the environment of h: pool[off .. off + len]; it can grow in place while it ends at the pool's top
        let (mut off, mut len, mut ls) = (this.en.ptop, 0u32, 0u32);
        macro_rules! go {
            ($x:expr) => {{
                h = $x;
                off = this.en.ptop;
                len = 0;
                ls = 0;
            }};
        }
        let mut went = 0u32; // nodes passed in this run and not noted
        // on to the node x with the wish for a field: it is known already, or this machine looks for it there
        macro_rules! pass {
            ($x:expr) => {{
                let x = $x;
                if went < FREE {
                    went += 1
                } else {
                    let y = this.e_core_of(x, wname, want);
                    if y != 0 {
                        this.en.got = true;
                        if wclo {
                            this.en.fclo = built(y);
                            return n0;
                        }
                        return y;
                    }
                    this.en.passed.push(x)
                }
                go!(x);
                continue;
            }};
        }
        macro_rules! bind {
            ($v:expr) => {{
                if off + len != this.en.ptop {
                    off = this.e_pool_again(off, len);
                }
                this.e_push_pool($v);
                len += 1;
            }};
        }
        macro_rules! const_arm {
            ($r:expr) => {{
                    let r = $r;
                    let i = inf(r.a);
                    let k = this.en.sp - s0;
                    match i.kind {
                        K_DEF => {
                            // Fast path: a definition with no native operation that is looked at and opens in one step
                            // (1 <= nlam < OPEN, body not wide: S_OPEN in `seen`). kind, op, flags and seen are the first
                            // four bytes of Info: one masked compare replaces the tests of kind, op, S_LOOK, nlam 0,
                            // nlam >= OPEN and F_WIDE. `k >= nlam` and the floor test stay; mode matters only there.
                            let w = unsafe { *(i as *const Info as *const u32) };
                            if w & OPENS == K_DEF as u32 | OPENS & 0xff << 24
                                && k >= i.nlam as usize
                                && !(mode == M_CORE && i.height <= floor)
                            {
                                mode &= 1; // M_STEP becomes M_CORE; M_FULL and M_CORE stay
                                // the two steps of the old code in one subtraction; the cold path does them one by
                                // one so that `steps` and `over` end exactly as two e_ticks would leave them
                                this.en.steps += 2;
                                this.en.left -= 2;
                                if this.en.left < 0 {
                                    if this.en.left < -1 {
                                        // the first step alone ran out: steps ends one lower
                                        this.en.left += 1;
                                        this.en.steps -= 1
                                    }
                                    this.en.over = true;
                                    return n0;
                                }
                            } else {
                                if i.op != 0 && mode != M_STEP {
                                    if mode != M_FULL {
                                        return this.e_rebuild(h, s0);
                                    }
                                    match this.e_nat_try(i.op, k) {
                                        Some(STUCK) => return this.e_rebuild(h, s0),
                                        Some(x) => {
                                            if this.en.sp == s0 {
                                                return this.e_whnf(x);
                                            }
                                            go!(x);
                                            continue;
                                        }
                                        None => {}
                                    }
                                    if this.en.over {
                                        return n0;
                                    }
                                    if (i.op == O_SUB || i.op == O_BLE || i.op == O_BEQ)
                                        && k == 2
                                        && this.e_nat_stuck(i.op)
                                    {
                                        return this.e_rebuild(h, s0);
                                    }
                                    if this.en.over {
                                        return n0;
                                    }
                                }
                                if mode == M_CORE && i.height <= floor {
                                    let c = this.e_inst(h, off, len, ls, 0);
                                    return this.e_rebuild(c, s0);
                                }
                                if mode == M_STEP {
                                    mode = M_CORE
                                }
                                if this.e_tick() {
                                    return n0;
                                }
                                if i.seen & S_LOOK == 0 {
                                    look_def_slow(r.a)
                                }
                                let i = inf(r.a);
                                let l = i.nlam as usize;
                                if l == 0 || l >= OPEN || k < l || nd(i.body).flags & F_WIDE != 0 {
                                    ls = this.e_const_sub(h, i, ls);
                                    h = i.value;
                                    off = this.en.ptop;
                                    len = 0;
                                    continue;
                                }
                                if this.e_tick() {
                                    return n0;
                                }
                            }
                            let i = inf(r.a);
                            let l = i.nlam as usize;
                            // a projection function `fun .. => BVAR v .i`: argument v goes straight to the PROJ arm
                            if i.seen & S_PROJFN != 0 {
                                // the step of the PROJ arm (the two of the opening are counted above)
                                if this.e_tick() {
                                    return n0;
                                }
                                #[cfg(audit)]
                                judge_open(i.value, i.body, l);
                                #[cfg(audit)]
                                this.e_const_sub(h, i, ls);
                                ls = 0;
                                let b = nd(i.body);
                                #[cfg(audit)]
                                if b.tag != PROJ || nd(b.c).tag != BVAR || nd(b.c).a as usize >= l || b.flags & F_WIDE != 0 {
                                    limit("AUDIT: a projection function marked so is not one")
                                }
                                let v = nd(b.c).a as usize;
                                // argument v lies at place v of the l arguments of this run; the spine asked for
                                // room for all of them before the first was written (73)
                                let p = unsafe { this.en.stk.as_ptr().add(this.en.sp - l + v) };
                                let cn = unsafe { (*p).n };
                                let cl = unsafe { Clo::len_ls(p) };
                                this.en.sp -= l;
                                let s = if cl == 0 {
                                    if cn & LATE != 0 {
                                        this.e_thunk(cn)
                                    } else {
                                        cn
                                    }
                                } else {
                                    let (off, len, ls) = unsafe { ((*p).off, (*p).len, (*p).ls) };
                                    this.e_inst(cn, off, len, ls, 0)
                                };
                                (b, s)
                            } else {
                            // Every lambda finds its argument: the body is read under them, in one step (R9). What makes
                            // the answer right, each tested with a planted error:
                            //  - there are as many arguments of this run as lambdas (k), and `nlam` is their number (OPEN);
                            //  - the value is closed, l is under the mask's width and no node of the body is wide: the mask
                            //    says exactly which arguments the body reads. The others are read by nobody: their entries
                            //    hold the node of their place, without its environment (poison in the audit build);
                            //  - the levels of the constant are put in where the body names one.
                            #[cfg(audit)]
                            judge_open(i.value, i.body, l);
                            let b = nd(i.body);
                            if b.flags & F_LP != 0 {
                                ls = this.e_const_sub(h, i, ls)
                            } else {
                                #[cfg(audit)]
                                this.e_const_sub(h, i, ls);
                                ls = 0
                            }
                            h = i.body;
                            off = this.en.ptop;
                            len = l as u32;
                            this.en.sp -= l;
                            unsafe {
                                if off as usize + l > POOL {
                                    limit("too deep")
                                }
                                // variable v is entry l - 1 - v of the environment and lies at place v of the stack
                                let t = this.en.stk.as_ptr().add(this.en.sp);
                                let q = this.en.pool.as_mut_ptr().add(off as usize + l - 1);
                                if l <= 8 {
                                    bind8(this, t, q, l, b.mask)
                                } else {
                                    bind_more(this as *mut Kernel, t, q, l, b.mask)
                                }
                                #[cfg(audit)]
                                judge_bound(this, t, q, l, b.mask);
                            }
                            this.en.ptop += len;
                            continue;
                            }
                        }
                        K_REC => {
                            if this.e_iota(i, k) {
                                if this.e_tick() {
                                    return n0;
                                }
                                ls = this.e_const_sub(h, i, ls);
                                h = this.en.last_rule;
                                off = this.en.ptop;
                                len = 0;
                            } else {
                                if this.en.over {
                                    return n0;
                                }
                                let c = this.e_inst(h, off, len, ls, 0);
                                return this.e_rebuild(c, s0);
                            }
                            continue;
                        }
                        K_LIFT | K_QIND => {
                            // Quot.lift α r β f h q, Quot.ind α r β h q: the function is argument 3
                            let q = if i.kind == K_LIFT { 5 } else { 4 };
                            if k > q {
                                let m = this.e_fc_at(this.en.sp - 1 - q);
                                let w = this.e_whnf(m);
                                if this.en.over {
                                    return n0;
                                }
                                let hr = nd(nd(w).head);
                                if nd(w).tag == APP && nargs(w) == 3 && hr.tag == CONST && inf(hr.a).kind == K_QMK {
                                    if this.e_tick() {
                                        return n0;
                                    }
                                    let f = this.e_fc_at(this.en.sp - 1 - 3);
                                    this.en.sp -= q;
                                    let at = this.en.sp - 1;
                                    this.en.stk[at] = built(nd(w).b);
                                    go!(f);
                                    continue;
                                }
                            }
                            let c = this.e_inst(h, off, len, ls, 0);
                            return this.e_rebuild(c, s0);
                        }
                        K_CTOR if r.a == this.en.k.succ_name && mode == M_FULL && k == 1 => {
                            let mut x = this.e_fc_at(this.en.sp - 1);
                            if nd(x).tag != NAT && nd(x).cell == 0 {
                                x = this.e_whnf(x)
                            }
                            if this.en.over {
                                return n0;
                            }
                            if let Some(v) = this.e_numeral(x) {
                                let Some(v) = this.e_succ(&v) else { return n0 };
                                this.en.sp -= 1;
                                return this.mk_nat(v);
                            }
                            return this.e_rebuild(h, s0);
                        }
                        K_CTOR if want != u32::MAX && k == i.np as usize + i.nf as usize && want < i.nf as u32 => {
                            let at = this.en.sp - 1 - i.np as usize - want as usize;
                            if wclo {
                                this.en.fclo = this.en.stk[at];
                                this.en.got = true;
                                return n0;
                            }
                            let x = this.e_fc_at(at);
                            this.en.got = true;
                            return x;
                        }
                        _ => {
                            let c = this.e_inst(h, off, len, ls, 0);
                            let x = this.e_rebuild(c, s0);
                            this.en.got = false;
                            return x;
                        }
                    }
            }};
        }
        loop {
            let r = nd(h);
            let (r, s) = match r.tag {
                APP => unsafe {
                    // the whole spine on the stack; room is asked once (73). The number of arguments is known
                    // before the first one (`nargs` is exact, 62), so the loop needs no tag test.
                    let sp = this.en.sp;
                    let k = nargs(h);
                    if sp + k > this.en.stk.len() {
                        limit("too many arguments")
                    }
                    // (proj p ... s) x y: the first l arguments of a known
                    // projection only supply the structure. Keep x,y on the
                    // stack as usual, without pushing and popping p,...,s.
                    // An unseen head still goes through const_arm and its look.
                    let head = nd(r.head);
                    let project = if head.tag == CONST {
                        let i = inf(head.a);
                        const PROJECTION: u8 = S_LOOK | S_OPEN | S_PROJFN;
                        if i.kind == K_DEF && i.op == 0 && i.seen & PROJECTION == PROJECTION
                            && k >= i.nlam as usize && !(mode == M_CORE && i.height <= floor)
                        {
                            Some(i)
                        } else { None }
                    } else { None };
                    if let Some(i) = project {
                        mode &= 1;
                        // Head unfolding, beta chain and projection.
                        if this.e_tick() || this.e_tick() || this.e_tick() {
                            return n0;
                        }
                        #[cfg(audit)]
                        {
                            judge_open(i.value, i.body, i.nlam as usize);
                            this.e_const_sub(r.head, i, ls);
                        }
                        let b = nd(i.body);
                        let mut app = h;
                        let l = i.nlam as usize;
                        // The stack has room for all k arguments. The rightmost
                        // k-l are precisely those left by const_arm after beta.
                        // Retain the original environment of each argument:
                        // the projection's own substitution does not apply to it.
                        if k > l {
                            let end = sp + (k - l);
                            if r.range == 0 && (ls == 0 || r.flags & F_LP == 0) {
                                for j in sp..end {
                                    let a = nd(app);
                                    *this.en.stk.get_unchecked_mut(j) = built(a.b);
                                    app = a.a;
                                }
                            } else {
                                for j in sp..end {
                                    let a = nd(app);
                                    let x = nd(a.b);
                                    let c = if x.tag == BVAR {
                                        // Copy even a delayed id verbatim, as in step!.
                                        if x.a >= len {
                                            limit("unbound projection argument")
                                        }
                                        built(this.en.pool[(off + len - 1 - x.a) as usize])
                                    } else if x.range == 0 && (ls == 0 || x.flags & F_LP == 0) {
                                        built(a.b)
                                    } else {
                                        Clo { n: a.b, off, len, ls }
                                    };
                                    *this.en.stk.get_unchecked_mut(j) = c;
                                    app = a.a;
                                }
                            }
                            this.en.sp = end;
                        }
                        #[cfg(audit)]
                        {
                            if b.tag != PROJ || nd(b.c).tag != BVAR || nd(b.c).a as usize >= l
                                || b.flags & F_WIDE != 0 || nargs(app) != l || nd(app).head != r.head
                                || this.en.sp != sp + k - l
                            {
                                limit("AUDIT: wrong projection prefix")
                            }
                            let mut a = h;
                            for j in sp..this.en.sp {
                                let v = nd(a);
                                let arg = nd(v.b);
                                let c = this.en.stk[j];
                                let right = if arg.tag == BVAR {
                                    arg.a < len && c.n == this.en.pool[(off + len - 1 - arg.a) as usize]
                                        && c.len == 0 && c.ls == 0
                                } else if arg.range == 0 && (ls == 0 || arg.flags & F_LP == 0) {
                                    c.n == v.b && c.len == 0 && c.ls == 0
                                } else {
                                    (c.n, c.off, c.len, c.ls) == (v.b, off, len, ls)
                                };
                                if !right {
                                    limit("AUDIT: wrong closure after projection")
                                }
                                a = v.a;
                            }
                        }
                        // Argument 0 in the body is the last one applied.
                        for _ in 0..nd(b.c).a {
                            app = nd(app).a;
                        }
                        let arg = nd(app).b;
                        // A saturated constructor keeps its head and arity through
                        // substitution. Project before forcing the other fields.
                        if this.en.sp == s0 && !WISH && mode == M_CORE {
                            if let Some(field) = e_field(arg, b.a, b.b) {
                                let node = this.e_inst(field, off, len, ls, 0);
                                return this.e_core(node);
                            }
                        }
                        let s = this.e_inst(arg, off, len, ls, 0);
                        ls = 0;
                        (b, s)
                    } else {
                    // A fixed head cannot consume any arguments. Instantiate the
                    // entire spine once, reusing the normal substitution memo.
                    // In particular do not unpack and rebuild a closed spine.
                    if sp == s0 {
                        let head = nd(r.head);
                        if head.tag == CONST {
                            let info = inf(head.a);
                            match info.kind {
                                K_DEF if mode == M_CORE && info.op == 0 && info.height <= floor => {
                                    return this.e_inst(h, off, len, ls, 0);
                                }
                                K_CTOR if mode == M_FULL && head.a == this.en.k.succ_name && k == 1 => {}
                                K_CTOR if want < info.nf as u32 && k == info.np as usize + info.nf as usize => {
                                    // The rightmost field is the outermost argument.
                                    // Mirror the normal APP arm's closure representation:
                                    // a bare variable can hold a delayed argument.
                                    let mut app = h;
                                    for _ in 0..(info.nf as u32 - 1 - want) {
                                        app = nd(app).a;
                                    }
                                    let arg = nd(app).b;
                                    let v = nd(arg);
                                    let c = if v.tag == BVAR {
                                        built(this.en.pool[(off + len - 1 - v.a) as usize])
                                    } else if v.range == 0 && (ls == 0 || v.flags & F_LP == 0) {
                                        built(arg)
                                    } else {
                                        Clo { n: arg, off, len, ls }
                                    };
                                    if wclo {
                                        this.en.fclo = c;
                                        this.en.got = true;
                                        return n0;
                                    }
                                    let answer = this.e_fc(c);
                                    this.en.got = true;
                                    return answer;
                                }
                                K_CTOR | K_INERT | K_QMK | K_IND => {
                                    let answer = this.e_inst(h, off, len, ls, 0);
                                    this.en.got = false;
                                    return answer;
                                }
                                _ => {}
                            }
                        }
                    }
                    let st = this.en.stk.as_mut_ptr();
                    let mut t = st.add(sp) as *mut __m128i;
                    let pool = this.en.pool.as_ptr();
                    // range and flags are joined upwards (facts): if the top node of the spine is closed and has
                    // no level parameter to put in, every argument below it is closed too, and goes onto the
                    // stack as a bare node id (73)
                    if r.range == 0 && (ls == 0 || r.flags & F_LP == 0) {
                        let mut node = h;
                        macro_rules! one {
                            ($t:expr) => {{
                                let x = nd(node);
                                _mm_store_si128($t, _mm_cvtsi32_si128(x.b as i32));
                                node = x.a;
                            }};
                        }
                        match k & 7 {
                            0 => {}
                            1 => one!(t),
                            2 => {
                                one!(t);
                                one!(t.add(1))
                            }
                            3 => {
                                one!(t);
                                one!(t.add(1));
                                one!(t.add(2))
                            }
                            4 => {
                                one!(t);
                                one!(t.add(1));
                                one!(t.add(2));
                                one!(t.add(3))
                            }
                            5 => {
                                one!(t);
                                one!(t.add(1));
                                one!(t.add(2));
                                one!(t.add(3));
                                one!(t.add(4))
                            }
                            6 => {
                                one!(t);
                                one!(t.add(1));
                                one!(t.add(2));
                                one!(t.add(3));
                                one!(t.add(4));
                                one!(t.add(5))
                            }
                            7 => {
                                one!(t);
                                one!(t.add(1));
                                one!(t.add(2));
                                one!(t.add(3));
                                one!(t.add(4));
                                one!(t.add(5));
                                one!(t.add(6))
                            }
                            _ => std::hint::unreachable_unchecked(),
                        }
                        t = t.add(k & 7);
                        let mut rounds = k >> 3;
                        while rounds != 0 {
                            let x0 = nd(node);
                            _mm_store_si128(t, _mm_cvtsi32_si128(x0.b as i32));
                            let x1 = nd(x0.a);
                            _mm_store_si128(t.add(1), _mm_cvtsi32_si128(x1.b as i32));
                            let x2 = nd(x1.a);
                            _mm_store_si128(t.add(2), _mm_cvtsi32_si128(x2.b as i32));
                            let x3 = nd(x2.a);
                            _mm_store_si128(t.add(3), _mm_cvtsi32_si128(x3.b as i32));
                            let x4 = nd(x3.a);
                            _mm_store_si128(t.add(4), _mm_cvtsi32_si128(x4.b as i32));
                            let x5 = nd(x4.a);
                            _mm_store_si128(t.add(5), _mm_cvtsi32_si128(x5.b as i32));
                            let x6 = nd(x5.a);
                            _mm_store_si128(t.add(6), _mm_cvtsi32_si128(x6.b as i32));
                            let x7 = nd(x6.a);
                            _mm_store_si128(t.add(7), _mm_cvtsi32_si128(x7.b as i32));
                            t = t.add(8);
                            node = x7.a;
                            rounds -= 1;
                        }
                        h = node;
                    } else {
                        let clo = _mm_setr_epi32(0, off as i32, len as i32, ls as i32);
                        let pbase = pool.add((off + len) as usize);
                        let mut node = h;
                        macro_rules! step {
                            ($t:expr) => {{
                                let r = nd(node);
                                let x = nd(r.b);
                                // a variable has range >= 1 (facts), so the test of its tag can come before the
                                // test of the range: the closed case is the one that needs both
                                let c = if x.tag == BVAR {
                                    // read without asking: a variable of a body the machine stands in is one its
                                    // environment has
                                    #[cfg(any(audit, debug_assertions))]
                                    if x.a >= len {
                                        limit("AUDIT: the head machine reads a variable its environment does not have")
                                    }
                                    _mm_cvtsi32_si128(*pbase.sub(1 + x.a as usize) as i32)
                                } else if x.range == 0 && (ls == 0 || x.flags & F_LP == 0) {
                                    _mm_cvtsi32_si128(r.b as i32)
                                } else {
                                    _mm_insert_epi32::<0>(clo, r.b as i32)
                                };
                                _mm_store_si128($t, c);
                                node = r.a;
                            }};
                        }
                        match k & 3 {
                            0 => {}
                            1 => step!(t),
                            2 => {
                                step!(t);
                                step!(t.add(1))
                            }
                            3 => {
                                step!(t);
                                step!(t.add(1));
                                step!(t.add(2))
                            }
                            _ => std::hint::unreachable_unchecked(),
                        }
                        t = t.add(k & 3);
                        let mut rounds = k >> 2;
                        while rounds != 0 {
                            step!(t);
                            step!(t.add(1));
                            step!(t.add(2));
                            step!(t.add(3));
                            t = t.add(4);
                            rounds -= 1;
                        }
                        h = node;
                    }
                    this.en.sp = sp + k;
                    // most heads of a spine are constants: go straight to that arm, not through the jump table
                    let hr = nd(h);
                    if hr.tag != CONST {
                        continue;
                    }
                    const_arm!(hr)
                    }
                },
                LAM => {
                    if this.en.sp == s0 {
                        return this.e_inst(h, off, len, ls, 0);
                    }
                    // one step: every lambda that finds an argument (R9)
                    if this.e_tick() {
                        return n0;
                    }
                    let mut r = r;
                    if off + len != this.en.ptop {
                        off = this.e_pool_again(off, len);
                    }
                    unsafe {
                        // as many as there are at most: the pool has room for them
                        if this.en.ptop as usize + (this.en.sp - s0) > POOL {
                            limit("too deep")
                        }
                        let st = this.en.stk.as_ptr();
                        let (mut t, end) = (st.add(this.en.sp), st.add(s0));
                        let q0 = this.en.pool.as_mut_ptr().add(this.en.ptop as usize);
                        let mut q = q0;
                        loop {
                            t = t.sub(1);
                            h = r.b;
                            r = nd(h);
                            let mut v = 0;
                            if r.mask & 1 != 0 {
                                v = (*t).n;
                                if Clo::len_ls(t) != 0 {
                                    this.en.th.push(*t);
                                    v = as_late(&this.en.th)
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
                        this.en.ptop += k;
                        this.en.sp = t.offset_from(st) as usize;
                    }
                    continue;
                }
                BVAR => {
                    let mut v = this.en.pool[(off + len - 1 - r.a) as usize];
                    if v & LATE != 0 {
                        // a lambda is entered where it stands; anything else is built, once
                        let mut c = this.en.th[late(v)];
                        while c.n & LATE != 0 {
                            c = this.en.th[late(c.n)]
                        }
                        if nd(c.n).tag == LAM && this.en.sp > s0 && (c.len > 0 || c.ls > 0) {
                            h = c.n;
                            off = c.off;
                            len = c.len;
                            ls = c.ls;
                            continue;
                        }
                        v = this.e_thunk(v);
                    }
                    if this.en.sp == s0 {
                        if mode == M_FULL {
                            if want != u32::MAX && e_moves(v) {
                                pass!(v)
                            }
                            return this.e_whnf(v);
                        }
                        if mode == M_CORE {
                            return this.e_core(v);
                        }
                    }
                    let v = if nd(v).tag == APP || nd(v).tag == PROJ { this.e_core(v) } else { v };
                    if this.en.over {
                        return n0;
                    }
                    go!(v);
                    continue;
                }
                LET => {
                    if this.e_tick() {
                        return n0;
                    }
                    let v = if nd(r.c).mask & 1 == 0 {
                        0
                    } else {
                        this.en.th.push(Clo { n: r.b, off, len, ls });
                        as_late(&this.en.th)
                    };
                    bind!(v);
                    h = r.c;
                    continue;
                }
                CELL if r.c != 0 => {
                    go!(r.c);
                    continue;
                }
                PROJ => {
                    if this.e_tick() {
                        return n0;
                    }
                    (r, this.e_inst(r.c, off, len, ls, 0))
                }
                CONST => const_arm!(r),
                _ => {
                    let c = this.e_inst(h, off, len, ls, 0);
                    return this.e_rebuild(c, s0);
                }
            };
            if this.en.sp > s0 && mode == M_FULL && is_rec(s) {
                let m = this.e_met(r, s, s0, want);
                if m != 0 {
                    return m;
                }
            }
            let mut w = me(s).whnf;
            if w == 0 {
                w = s;
                let direct = e_field(s, r.a, r.b);
                if let Some(field) = direct {
                    if this.en.sp == s0 && mode == M_CORE {
                        return this.e_core(field);
                    }
                } else {
                    let m = this.e_core_of(s, r.a, r.b);
                    if m != 0 {
                        if this.en.sp == s0 && mode == M_FULL {
                            if want != u32::MAX && e_moves(m) {
                                pass!(m)
                            }
                            return this.e_whnf(m);
                        }
                        if this.en.sp == s0 && mode == M_CORE {
                            return m;
                        }
                        go!(m);
                        continue;
                    }
                    // read on by this machine: another field is wanted of the value, or arguments wait for it
                    let on = if this.en.sp == s0 { want != u32::MAX } else { true };
                    let t1 = this.en.passed.len();
                    let mut x = if on {
                        this.e_run_field_clo(s, r.a, r.b)
                    } else {
                        this.e_run_field(s, r.a, r.b)
                    };
                    let got = std::mem::replace(&mut this.en.got, false);
                    if this.en.over {
                        return n0;
                    }
                    if got && on {
                        let c = this.en.fclo;
                        // (a node that waits for its answer needs the field built)
                        if (c.len != 0 || c.ls != 0)
                            && nd(c.n).work >= READ_ON
                            && this.en.passed.len() == t1
                        {
                            // a constructor's application, a definition's, or a lambda: entered where it
                            // stands, never built
                            let t = nd(c.n);
                            let g = nd(t.head);
                            if if this.en.sp > s0 {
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
                        x = this.e_fc(c);
                    }
                    if got && this.en.passed.len() > t1 {
                        // before the wish of this run goes on to x: its notes are no notes for this field
                        x = this.e_core(x);
                        if this.en.over {
                            return n0;
                        }
                        this.e_passed_field(t1, r.a, r.b, x)
                    }
                    if got {
                        if this.en.sp == s0 && mode == M_FULL {
                            if want != u32::MAX && e_moves(x) {
                                pass!(x)
                            }
                            return this.e_whnf(x);
                        }
                        let y = this.e_core(x);
                        if this.en.over {
                            return n0;
                        }
                        this.e_core_is(s, r.a, r.b, y);
                        if this.en.sp == s0 && mode == M_CORE {
                            return y;
                        }
                        go!(y);
                        continue;
                    }
                    w = x;
                    me(s).whnf = w;
                    if this.en.passed.len() > t1 {
                        this.e_passed_whnf(t1, w)
                    }
                }
            }
            let f = if nd(w).tag == STR || nd(w).tag == BYTES {
                this.e_lit_field(w, r.b)
            } else {
                e_field(w, r.a, r.b)
            };
            if this.en.over {
                return n0;
            }
            match f {
                Some(x) => {
                    if this.en.sp == s0 {
                        if mode == M_FULL {
                            if want != u32::MAX && e_moves(x) {
                                pass!(x)
                            }
                            return this.e_whnf(x);
                        }
                        if mode == M_CORE {
                            return this.e_core(x);
                        }
                    }
                    go!(x)
                }
                None => {
                    let p = this.mk_proj(r.a, r.b, s);
                    return this.e_rebuild(p, s0);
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
        #[cfg(audit)]
        {
            // the flags of a recursor are made with its type's (Info::make): the type is declared before its recursors
            let eta = inf(i.ind).flags & I_ETA != 0;
            if (i.flags & I_ETA != 0) != eta {
                limit("AUDIT: a recursor's eta flag")
            }
            if (i.flags & I_RARE != 0) != ((i.flags & I_K != 0 || eta) && i.nrules == 1) {
                limit("AUDIT: a recursor's rare flag")
            }
        }
        let pm = i.np as usize + i.nm as usize; // parameters, motives, minors
        let mj = pm + i.ni as usize;
        if k <= mj || i.nrules == 0 {
            return false;
        }
        let base = self.en.sp - 1 - mj;
        let m = self.e_fc_at(base);
        let mut w = 0;
        // I_RARE: the recursor has K or eta and one rule (Info::make)
        if i.flags & I_RARE != 0 {
            let (x, done) = self.e_iota_rare(i, m, base, mj, pm);
            if done {
                return x != 0;
            }
            w = x;
        }
        if w == 0 {
            // A major premise that is already an application of a constructor (not Nat.succ, which e_whnf may
            // reduce) is what e_whnf returns at once, without a step: go straight to its rule.
            let r = nd(m);
            let h = nd(r.head);
            if h.tag == CONST {
                let c = inf(h.a);
                if c.kind == K_CTOR && h.a != self.en.k.succ_name {
                    return self.e_iota_ctor(i, m, h.a, c, base, mj, pm);
                }
            }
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
        if h.tag == CONST {
            let c = inf(h.a);
            if c.kind == K_CTOR {
                return self.e_iota_ctor(i, w, h.a, c, base, mj, pm);
            }
        }
        if i.flags & I_ETA != 0 && i.nrules == 1 {
            return self.e_eta_major(i, w, base, mj, pm);
        }
        false
    }
    /// K and eta: a recursor whose inductive type has K or eta, with one rule (rare). `(w, true)`: the answer is
    /// `w != 0`; `(w, false)`: go on with w.
    #[cold]
    #[inline(never)]
    fn e_iota_rare(&mut self, i: &Info, m: u32, base: usize, mj: usize, pm: usize) -> (u32, bool) {
        let mut w = 0;
        if i.flags & I_K != 0 {
            w = self.e_k_major(m, i.ind);
            if self.en.over {
                return (0, true);
            }
        }
        if w == 0 && i.flags & I_ETA != 0 && !is_ctor_app(m) && self.e_can_be_prop(i.ind) {
            // a proof is taken apart as it is: reducing it may not end
            let p = self.e_is_proof(m);
            if self.en.over {
                return (0, true);
            }
            if p {
                return (self.e_eta_major(i, m, base, mj, pm) as u32, true);
            }
        }
        (w, false)
    }
    /// The rule of a constructor's application w (name ctor, record c) fires on the stack at base.
    #[inline(always)]
    fn e_iota_ctor(&mut self, i: &Info, w: u32, ctor: u32, c: &Info, base: usize, mj: usize, pm: usize) -> bool {
        if c.ind != i.ind || nargs(w) != c.np as usize + c.nf as usize {
            return false;
        }
        let Some(nf) = self.e_rule_cidx(i, ctor, c.cidx as usize) else { return false };
        if nf != c.nf as usize {
            self.e_dead("a rule with a wrong number of fields");
            return false;
        }
        self.e_shift(base, mj, pm, nf);
        // the fields are the last nf arguments of w, the last one first; nargs is exact (62). There is room: `e_shift` has
        // asked for nf + pm entries above base
        let stk = self.en.stk.as_mut_ptr();
        let mut x = w;
        for j in 0..nf {
            let xr = nd(x);
            unsafe { *stk.add(base + j) = built(xr.b) };
            x = xr.a;
        }
        true
    }
    /// The rule of constructor `ctor` becomes `last_rule`; the answer is its number of fields.
    #[inline(always)]
    fn e_rule_for(&mut self, i: &Info, ctor: u32) -> Option<usize> {
        self.e_rule_cidx(i, ctor, inf(ctor).cidx as usize)
    }
    /// The same when the constructor's index is known: the rule at `cidx` when its name is there, else a search.
    #[inline(always)]
    fn e_rule_cidx(&mut self, i: &Info, ctor: u32, c: usize) -> Option<usize> {
        let base = i.rules as usize;
        let n = i.nrules as usize;
        let rules = self.env.rules.as_ptr();
        #[cfg(audit)]
        if base + n > self.env.rules.len() {
            limit("AUDIT: a recursor's rules are not in the table")
        }
        if c < n {
            let ru = unsafe { *rules.add(base + c) };
            if ru[0] == ctor {
                self.en.last_rule = ru[2];
                return Some(ru[1] as usize);
            }
        }
        let rs = unsafe { std::slice::from_raw_parts(rules.add(base), n) };
        let ru = *rs.iter().find(|x| x[0] == ctor)?;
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
            if to + pm > STK {
                limit("too many arguments")
            }
            // whole 16-byte entries, 32 bytes at a time. Up to 4 entries are loaded before any is stored, so
            // the ranges may overlap; above that the direction follows `to`.
            let st = self.en.stk.as_mut_ptr();
            unsafe {
                match pm {
                    0 => {}
                    1 => *st.add(to) = *st.add(from),
                    2 => {
                        let a = _mm256_loadu_si256(st.add(from) as *const __m256i);
                        _mm256_storeu_si256(st.add(to) as *mut __m256i, a);
                    }
                    3 => {
                        let a = _mm256_loadu_si256(st.add(from) as *const __m256i);
                        let b = *st.add(from + 2);
                        _mm256_storeu_si256(st.add(to) as *mut __m256i, a);
                        *st.add(to + 2) = b;
                    }
                    4 => {
                        let a = _mm256_loadu_si256(st.add(from) as *const __m256i);
                        let b = _mm256_loadu_si256(st.add(from + 2) as *const __m256i);
                        _mm256_storeu_si256(st.add(to) as *mut __m256i, a);
                        _mm256_storeu_si256(st.add(to + 2) as *mut __m256i, b);
                    }
                    _ => {
                        if to > from {
                            let mut i = pm;
                            while i >= 2 {
                                i -= 2;
                                let v = _mm256_loadu_si256(st.add(from + i) as *const __m256i);
                                _mm256_storeu_si256(st.add(to + i) as *mut __m256i, v);
                            }
                            if i != 0 {
                                *st.add(to) = *st.add(from);
                            }
                        } else {
                            let mut i = 0;
                            while i + 2 <= pm {
                                let v = _mm256_loadu_si256(st.add(from + i) as *const __m256i);
                                _mm256_storeu_si256(st.add(to + i) as *mut __m256i, v);
                                i += 2;
                            }
                            if i < pm {
                                *st.add(to + i) = *st.add(from + i);
                            }
                        }
                    }
                }
            }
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
            let v = self.e_succ(&v)?;
            return Some(self.mk_nat(v));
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
        if (op == O_BLE || op == O_BEQ) && nd(x).cell != 0 {
            // a variable or a term that is stuck on one: whatever y is, this has no value, and y may be long to find
            let w = self.e_whnf(x);
            if self.en.over {
                return None;
            }
            if nd(w).tag != NAT {
                let (b, k) = self.e_offset(w);
                if b != 0 && k == 0 {
                    return None;
                }
            }
        }
        let mut wy = self.e_whnf(y);
        if self.en.over {
            return None;
        }
        if nd(wy).tag != NAT && self.e_is0(wy) {
            wy = self.mk_nat64(0)
        }
        if nd(wy).tag != NAT && op != O_BLE && op != O_BEQ {
            // Lean's kernel looks at the first number first, and may refuse it
            if nd(x).cell == 0 && nd(y).cell == 0 {
                self.e_whnf(x);
            }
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
            O_SUB => a.sub(&b),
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
            O_ADD | O_MUL | O_SHL | O_POW => {
                let v = match op {
                    O_ADD => crate::native::made(a.add(&b)),
                    O_MUL => crate::native::mul(&a, &b),
                    O_POW => crate::native::pow(&a, &b),
                    _ => crate::native::shl(&a, &b),
                };
                self.e_long(v)?
            }
            O_SHR => match b.to_u64() {
                Some(s) if s < a.bits() => a.shr(s),
                _ => Nat::from_u64(0),
            },
            _ => return None,
        };
        // a step for every 2^18 bits: a chain of the longest numbers is not cheap
        self.en.steps += v.bits() >> 18;
        self.en.left -= (v.bits() >> 18) as i64;
        Some(self.mk_nat(v))
    }
    /// The number, if it is one that Lean's kernel computes. If not, the whole question ends: whether Lean's kernel gets
    /// to this number hangs on the order of its steps, which is not the engine's. The plain rules go in that order and
    /// decide (`e_plain`), so the engine alone never says no, and never declines, because of a refused number.
    #[inline(always)]
    fn e_long(&mut self, v: Long) -> Option<Nat> {
        match v {
            Long::Is(v) => Some(v),
            _ => {
                self.e_refused();
                None
            }
        }
    }
    fn e_succ(&mut self, v: &Nat) -> Option<Nat> {
        self.e_long(crate::native::made(v.add(&Nat::from_u64(1))))
    }
    #[cold]
    #[inline(never)]
    pub(crate) fn e_refused(&mut self) {
        (self.en.hit, self.en.over, self.en.left) = (true, true, -1)
    }
    fn e_op_name(&self, op: crate::prelude::Op) -> Option<u32> {
        self.pre.ops.iter().find(|(_, &o)| o == op).map(|(&n, _)| n)
    }
}
/// How many nodes one search for a field passes without a note: a long chain of names, asked at every place of it, would
/// else cost the square of its length.
const FREE: u32 = if cfg!(any(tiny, audit)) { 0 } else { 8 };
/// Would `e_whnf` have to run the machine for n? Not when its head stays, and not when the answer is known: then nothing
/// is built for it.
#[inline(always)]
fn e_moves(n: u32) -> bool {
    let r = nd(n);
    let h = nd(r.head);
    match r.tag {
        APP | CONST => {
            (h.tag != CONST || !matches!(inf(h.a).kind, K_IND | K_INERT | K_QMK | K_CTOR))
                && (h.tag != CELL || h.c != 0)
                && me(n).whnf == 0
        }
        PROJ | LET => me(n).whnf == 0,
        CELL => r.c != 0 && me(n).whnf == 0,
        _ => false,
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
