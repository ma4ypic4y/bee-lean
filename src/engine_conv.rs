//! Engine: equality of nodes without loose variables. The order of the rules was found by counting: of the orders
//! tried, this one took the fewest instructions on mathlib.
use crate::clo::*;
use crate::engine::*;
use crate::engine_head::*;
use crate::engine_inst::*;
use crate::heap::*;
use crate::info::*;
use crate::kernel::*;
use crate::nat::Nat;
use crate::pair::tele::PSORT_NONE;
use std::mem::offset_of;

/// Steps for the comparison of the arguments of one definition: a probe that says "equal" or hands over to unfolding.
pub(crate) const B_ABBREV: u64 = 512;
pub(crate) const B_DEF: u64 = 4096;
/// For what a recursor or a quotient's function is applied to. Lean's kernel reduces these before it looks at the
/// arguments, so an argument that is thrown away may be one that nobody can compute (`x <<< 2^32` counts down from
/// 2^32). Without an answer in so many steps they are reduced, too; one that cannot be reduced is compared to the end
/// (`e_stuck`). In Lean's own library no such comparison takes 512 steps.
const B_REC: u64 = if cfg!(tiny) { 16 } else { 1 << 16 };
/// The same while `e_probe_again` asks how far the reduction gets.
const B_TRIAL: u64 = B_REC / 1024 + 2;
/// So many forms of one side are looked at while the value of the other waits.
const WAIT: usize = 64;
/// Steps for the value of a closed number before the terms are compared as they stand: what both sides share need not
/// be computed.
const B_NUM: u64 = 1024;
/// For a look at what Lean's kernel computes (`e_follow`): room for sixteen of the longest numbers (`e_nat_op`). On mathlib
/// no look takes more than 1,128 steps (22 turns); one that is not done here is the plain rules' question. A look may spend
/// all of it for nothing, and a file has as many looks as it likes, so it is not more than this (gen_look_door.py).
const B_FOLLOW: u64 = if cfg!(tiny) { 1 << 10 } else { 1 << 16 };

/// What the native operations at two heads say: an answer, nothing moves any more, or the two terms as they are now.
enum Ops {
    Said(bool),
    Stuck,
    Now(u32, u32),
}

/// Spines with so many arguments or fewer are asked in `e_stuck_args` itself: `Rec::nargs` is exact there.
const FEW_ARGS: usize = if NARGS_MAX as usize - 1 < 8 { NARGS_MAX as usize - 1 } else { 8 };

/// What the rules of a round ask of one side (`e_side_of`). The fields of the constant's `Info` are read once here, so
/// that the loop never holds the record of a constant across a call.
#[derive(Clone, Copy)]
pub(crate) struct Look {
    is: u8,
    w: u32,       // first word of the constant's `Info`: kind, op, flags, seen; 0 without a constant
    name: u32,    // of the constant at the head, else 0
    height: u32,  // of that constant, for L_DEF
}
pub(crate) const L_DEF: u8 = 1; // a definition at the head
pub(crate) const L_RIGID: u8 = 2; // the head never moves
pub(crate) const L_MOVES: u8 = 4; // `e_core` may say something else than the node itself
pub(crate) const L_SHOWS: u8 = 8; // a number, a successor, a sum with a number (`e_shows`)
pub(crate) const L_QUICK: u8 = 16; // `e_quick` knows the tag
const L_HEAD: u8 = 32; // `TAGS` only: the head says it
pub(crate) const L_CON: u8 = 32; // a constant at the head
pub(crate) const L_NOPR: u8 = 64; // for the first look at a: no proof (`e_is_proof_look`)
// One entry a byte value: no mask, no bounds check. 256 bytes each, in the binary.
pub(crate) const TAGS: [u8; 256] = {
    let mut t = [0; 256];
    t[APP as usize] = L_HEAD;
    t[CONST as usize] = L_HEAD;
    t[PROJ as usize] = L_MOVES;
    t[LET as usize] = L_MOVES;
    t[CELL as usize] = L_RIGID;
    t[SORT as usize] = L_RIGID | L_QUICK | L_NOPR;
    t[PI as usize] = L_RIGID | L_QUICK | L_NOPR;
    t[LAM as usize] = L_RIGID | L_QUICK;
    t[NAT as usize] = L_RIGID | L_QUICK | L_NOPR | L_SHOWS;
    t[STR as usize] = L_RIGID | L_QUICK | L_NOPR;
    t[BYTES as usize] = L_RIGID | L_QUICK | L_NOPR;
    t
};
pub(crate) const KINDS: [u8; 256] = {
    let mut t = [L_CON; 256];
    t[K_DEF as usize] = L_CON | L_DEF;
    t[K_INERT as usize] = L_CON | L_RIGID;
    t[K_IND as usize] = L_CON | L_RIGID;
    t[K_CTOR as usize] = L_CON | L_RIGID;
    t[K_QMK as usize] = L_CON | L_RIGID;
    t[K_REC as usize] = L_CON | L_MOVES;
    t[K_LIFT as usize] = L_CON | L_MOVES;
    t[K_QIND as usize] = L_CON | L_MOVES;
    t
};
pub(crate) const QUICK: u32 = 1 << SORT | 1 << PI | 1 << LAM | 1 << NAT | 1 << STR | 1 << BYTES;

/// R8: does `fb` equal the class of a left form, or `fa` the class of a right form? `past` holds the last eight pairs,
/// (0, 0) where empty; its words are the left form, the right form, ... The usual case: no form is in a class (`uf` 0),
/// so a form is its own root and the ids are compared; if any is in a class the caller asks `e_find` of each as before.
/// 1: equal, 0: not, 2: some form is in a class.
#[inline(always)]
fn past_hit(past: &[(u32, u32); 8], fa: u32, fb: u32) -> u8 {
    use std::arch::x86_64::*;
    // SAFETY: the 64 bytes of `past`; the `uf` words of sixteen ids of nodes (heap.rs: the table spans every id). The
    // gather takes signed indices, so the top bit is flipped and the base moved up by 2^31 entries (8 GiB)
    unsafe {
        let p = past.as_ptr() as *const __m256i;
        let (x, y) = (_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)));
        // lanes: left, right, left, right ...; the left forms against fb, the right forms against fa
        let f = _mm256_set1_epi64x((fb as u64 | (fa as u64) << 32) as i64);
        let hit = _mm256_or_si256(_mm256_cmpeq_epi32(x, f), _mm256_cmpeq_epi32(y, f));
        let base = (MEMOS_AT + offset_of!(Memo, uf) + (1 << 33)) as *const i32;
        let top = _mm256_set1_epi32(i32::MIN);
        let u = _mm256_i32gather_epi32::<4>(base, _mm256_xor_si256(x, top));
        let v = _mm256_i32gather_epi32::<4>(base, _mm256_xor_si256(y, top));
        let any = _mm256_or_si256(_mm256_or_si256(u, v), hit);
        if _mm256_testz_si256(any, any) != 0 {
            0
        } else if _mm256_testz_si256(hit, hit) == 0 {
            1
        } else {
            2
        }
    }
}

impl Kernel {
    #[inline(always)]
    pub(crate) fn e_find(&mut self, mut x: u32) -> u32 {
        loop {
            let p = me(x).uf;
            if p == 0 {
                return x;
            }
            let q = me(p).uf;
            if q == 0 {
                return p;
            }
            me(x).uf = q;
            x = q;
        }
    }
    fn e_union(&mut self, a: u32, b: u32) {
        let (a, b) = (self.e_find(a), self.e_find(b));
        if a != b {
            if a < b {
                me(b).uf = a
            } else {
                me(a).uf = b
            }
        }
    }
    /// Half of all questions end at the first line or the second; they are asked where they come up.
    #[inline(always)]
    pub(crate) fn e_conv(&mut self, a: u32, b: u32) -> bool {
        if a == b {
            return true;
        }
        let (x, y) = (self.e_find(a), self.e_find(b));
        x == y || self.e_conv_new(a, b, x, y)
    }
    /// Every pair that the machine code of `engine_same.rs` does not answer. `tried`: it did all this up to the arguments of
    /// the two spines, which were compared in vain.
    #[inline(never)]
    #[cfg_attr(not(any(audit, shadow)), allow(dead_code))]
    pub(crate) fn e_conv_far(&mut self, a: u32, b: u32, x: u32, y: u32, tried: bool) -> bool {
        let (x, y) = if x < y { (x, y) } else { (y, x) };
        let key = (x as u64) << 32 | y as u64;
        let s = (key.wrapping_mul(0x9E3779B97F4A7C15) >> (64 - NEGB)) as usize;
        let r = 'r: {
            if !tried {
                self.e_deep();
                if QUICK >> nd(a).tag & QUICK >> nd(b).tag & 1 != 0 {
                    if let Some(r) = self.e_quick(a, b) {
                        if self.en.over {
                            return false;
                        }
                        if r {
                            self.audit_nodes("quick", a, b);
                            self.e_union(x, y)
                        }
                        return r;
                    }
                }
                if self.en.neg[s] == key {
                    return false;
                }
                if self.e_tick() {
                    return false;
                }
                if let Some(r) = self.e_conv_first(a, b) {
                    break 'r r;
                }
                if self.en.over {
                    return false;
                }
            }
            // one look at each side answers the proof and the loop
            let (la, lb) = (self.e_side_of(a), self.e_side_of(b));
            self.e_conv_loop(a, b, la, lb)
        };
        if self.en.over {
            return false;
        }
        if r {
            self.audit_nodes("conv_slow", a, b);
            self.e_union(x, y)
        } else {
            self.en.neg[s] = key
        }
        r
    }
    /// The arguments of two spines a and b of one constant were asked by the machine code under the limit that stands,
    /// before it `lim` stood there: what `e_probe` and the rest of `e_conv_far` do then. x and y: the classes at the entry.
    /// `all`: 0 one argument is different, 1 all are equal, 2 none was asked, for they were compared in vain before.
    #[inline(never)]
    pub(crate) fn e_conv_after(&mut self, a: u32, b: u32, x: u32, y: u32, lim: u64, all: u32) -> bool {
        if all != 2 {
            let dry = self.e_close_probe(lim);
            if self.en.over {
                return false;
            }
            if all == 1 && !dry {
                self.e_union(x, y);
                return true;
            }
            if !dry && inf(nd(nd(a).head).a).kind == K_IND {
                let key = if x < y { (x as u64) << 32 | y as u64 } else { (y as u64) << 32 | x as u64 };
                self.en.neg[(key.wrapping_mul(0x9E3779B97F4A7C15) >> (64 - NEGB)) as usize] = key;
                return false;
            }
            self.e_vain(a, b, dry)
        }
        self.e_conv_tried(a, b, x, y)
    }
    /// Answers that need no reduction.
    #[inline(always)]
    pub(crate) fn e_quick(&mut self, a: u32, b: u32) -> Option<bool> {
        let (x, y) = (nd(a), nd(b));
        match (x.tag, y.tag) {
            (SORT, SORT) => Some(self.e_level_eq(x.a, y.a)),
            (LAM, LAM) | (PI, PI) => Some(self.e_conv_binder(a, b)),
            // two ids may be one number: by value (condition 53)
            (NAT, NAT) => Some(
                x.a == y.a && x.b == y.b && x.c == y.c
                    || x.c != 0 && y.c != 0 && self.ex.natval(a) == self.ex.natval(b),
            ),
            (STR, STR) => Some(x.a == y.a || self.ex.str(x.a) == self.ex.str(y.a)),
            (BYTES, BYTES) => Some(x.a == y.a || self.ex.bytes(x.a) == self.ex.bytes(y.a)),
            (SORT, PI) | (PI, SORT) => Some(false),
            _ => None,
        }
    }
    /// Two binders of one kind: a comparison of closures with its own local variables.
    fn e_conv_binder(&mut self, a: u32, b: u32) -> bool {
        let (lf, lb) = (self.en.lf, self.en.lbase);
        self.en.lf = self.en.ln;
        self.en.lbase = nd(a).cell.max(nd(b).cell) as u32;
        let r = self.cw(Cl { n: a, e: 0, k: 0 }, Cl { n: b, e: 0, k: 0 });
        self.en.ln = self.en.lf;
        self.en.lf = lf;
        self.en.lbase = lb;
        r
    }

    // ------------------------------------------------------------------------------------------ arguments under a
    // budget
    /// Only a definition, a recursor, `Quot.lift` and `Quot.ind` have one: for the others `e_open_probe` would lower
    /// nothing and `e_close_probe` could not run dry, so `e_probe` and `cw_go` do not call them. The one place that
    /// says so.
    #[inline(always)]
    pub(crate) fn e_has_budget(i: &Info) -> bool {
        (1u32 << K_DEF | 1 << K_REC | 1 << K_LIFT | 1 << K_QIND) >> i.kind & 1 != 0
    }
    #[inline(always)]
    pub(crate) fn e_budget(&self, i: &Info) -> u64 {
        if i.kind == K_DEF {
            if i.height == u32::MAX || i.height == 0 {
                B_ABBREV
            } else {
                B_DEF
            }
        } else if Self::e_has_budget(i) {
            self.e_rec_budget()
        } else {
            u64::MAX
        }
    }
    /// `B_REC`, but every second one after the first that ran dry has twice as much, every fourth four times, and so on:
    /// m that run dry cost m * (1 + log2(m) / 2) * `B_REC` steps together, and arguments that need S steps get them
    /// after S / `B_REC` others, also when each turn of a recursor makes them anew. In a trial `B_TRIAL`: there it is
    /// asked how far the reduction gets.
    #[inline(always)]
    fn e_rec_budget(&self) -> u64 {
        if self.en.trial {
            B_TRIAL
        } else {
            B_REC << (self.en.dry + 1).trailing_zeros()
        }
    }
    #[inline(always)]
    pub(crate) fn e_open_probe(&mut self, budget: u64) -> u64 {
        // the limit is steps + left; a probe only lowers left (the budget left), never steps
        let lim = self.en.steps.wrapping_add(self.en.left as u64);
        if budget != u64::MAX {
            let b = budget.min(i64::MAX as u64) as i64;
            if b < self.en.left {
                self.en.left = b
            }
        }
        lim
    }
    /// True when the probe ran out of its own budget, and not of the budget around it. Only here `over` is ever
    /// cleared, and never when something else than a budget set it.
    #[inline(always)]
    pub(crate) fn e_close_probe(&mut self, lim: u64) -> bool {
        let left = lim.wrapping_sub(self.en.steps) as i64;
        self.en.left = left;
        // `over` is asked, not the sign of what was left: a long number takes its steps without a look at the limit
        if self.en.over {
            if left >= 0 && self.en.dead == "" && !self.en.hit {
                self.en.over = false;
                return true;
            }
            // what ended the whole question is no budget: the next step says so again
            self.en.left = left.min(-1)
        }
        false
    }
    /// Pairs whose arguments were compared in vain (different, or the budget ran out): not again.
    #[inline(always)]
    fn e_fp_slot(a: u32, b: u32) -> usize {
        (((a as u64) << 32 | b as u64).wrapping_mul(0x9E3779B97F4A7C15) >> (64 - FPB)) as usize
    }
    #[inline(always)]
    fn e_failed(&self, a: u32, b: u32) -> bool {
        // the slot has FPB bits, the table 1 << FPB entries: no bounds check
        unsafe { *self.en.fp_at.add(Self::e_fp_slot(a, b)) == [a, b] }
    }
    #[inline(always)]
    pub(crate) fn e_set_failed(&mut self, a: u32, b: u32) {
        unsafe { *self.en.fp_at.add(Self::e_fp_slot(a, b)) = [a, b] }
    }
    /// The arguments were compared in vain. In a trial a recursor has a few steps for them, and what stands around it
    /// may have run dry for that: it is asked again outside, with all its steps.
    #[inline(always)]
    fn e_vain(&mut self, a: u32, b: u32, dry: bool) {
        if !(dry && self.en.trial) {
            self.e_set_failed(a, b)
        }
    }
    /// The k arguments of two spines pairwise, the first one first; positions of the mask are proofs of one proposition
    /// when the others are equal.
    #[inline(always)]
    fn e_conv_args(&mut self, a: u32, b: u32, k: usize, mask: u64) -> bool {
        if k == 1 {
            return mask & 1 != 0 || self.e_conv(nd(a).b, nd(b).b);
        }
        // The pairs not in one class wait in the pool, the last argument first. Not on the machine's stack: this text
        // stands inside functions that call themselves, and what it took there a file nested deep would pay at each level
        let p0 = self.en.ptop;
        let (mut m, mut j, mut u, mut v) = (0, k, a, b);
        let mut last = [0; 4];
        while j > 0 && u != v {
            let (ru, rv) = (nd(u), nd(v));
            j -= 1;
            if ru.b != rv.b && !(j < 64 && mask >> j & 1 != 0) {
                let (c, d) = (self.e_find(ru.b), self.e_find(rv.b));
                if c != d {
                    self.e_push_pool(ru.b);
                    self.e_push_pool(rv.b);
                    last = [ru.b, rv.b, c, d];
                    m += 1
                }
            }
            u = ru.a;
            v = rv.a
        }
        if m == 0 {
            return true;
        }
        // the pair recorded last is the first argument: nothing was united since the walk, c and d are its classes
        let mut ok = self.e_conv_new(last[0], last[1], last[2], last[3]);
        while ok && m > 1 {
            m -= 1;
            let at = (p0 + 2 * (m - 1)) as usize;
            ok = self.e_conv(self.en.pool[at], self.en.pool[at + 1])
        }
        self.en.ptop = p0;
        ok
    }
    /// Two applications of one constant: true when the arguments are equal, false when that settles it (an inductive
    /// type), None: unfold.
    #[inline(always)]
    pub(crate) fn e_probe(&mut self, a: u32, b: u32, k: usize, name: u32) -> Option<bool> {
        if self.e_failed(a, b) {
            return None;
        }
        let i = self.tele(name);
        if !Self::e_has_budget(i) {
            let r = self.e_conv_args(a, b, k, if k <= i.arity as usize { i.pmask } else { 0 });
            if self.en.over {
                return None;
            }
            if r {
                return if !i.computed() || self.e_probe_yes(a, b, i.kind) { Some(true) } else { None };
            }
            if i.kind == K_IND {
                return Some(false);
            }
            self.e_set_failed(a, b);
            return None;
        }
        let (mask, most) = (if k <= i.arity as usize { i.pmask } else { 0 }, self.e_budget(i));
        // where less is left than a limit of its own, the one around it is the limit, and the arguments come first
        if i.kind != K_DEF && self.en.dry != 0 && !self.en.trial && self.en.left >= most as i64 {
            return self.e_probe_again(a, b, i, 0);
        }
        let lim = self.e_open_probe(most);
        let r = self.e_conv_args(a, b, k, mask);
        let dry = self.e_close_probe(lim);
        if self.en.over {
            return None;
        }
        if dry && i.kind != K_DEF && !self.en.trial {
            self.en.dry += 1;
            return self.e_probe_again(a, b, i, B_REC);
        }
        if r && !dry {
            // Lean's kernel compares arguments first only below a definition with a height
            return if i.kind != K_REC && !i.computed() || self.e_probe_yes(a, b, i.kind) { Some(true) } else { None };
        }
        if !dry && i.kind == K_IND {
            return Some(false);
        }
        self.e_vain(a, b, dry);
        None
    }
    /// `e_probe` for two recursors (or functions out of a quotient) once a comparison of such arguments ran dry in the
    /// question. No order is right for all: an argument that is thrown away may be one that nobody can compute, and the
    /// recursor may turn more often than anybody can wait for. What does not move is compared by its arguments, to the
    /// end: a nest of n such recursors is not compared in vain at each level. For the others the arguments have
    /// `e_rec_budget`, then what comes out of the reduction has an eighth of it (`trial`), and then it goes on without
    /// this pair. `had`: so many steps the arguments have had just now.
    #[cold]
    #[inline(never)]
    fn e_probe_again(&mut self, a: u32, b: u32, i: &Info, had: u64) -> Option<bool> {
        // a proof is not reduced: who asked compares the propositions next
        let la = self.e_side_of(a);
        if self.e_is_proof_look(a, &la) || self.en.over {
            return None;
        }
        let k = nargs(a);
        let mask = if k <= i.arity as usize { i.pmask } else { 0 };
        let mut most = if had != 0 { had } else { self.e_rec_budget() };
        loop {
            // the reduction alone may take longer than anybody can wait for: then both get twice as much
            let lim = self.e_open_probe(most);
            let x = self.e_core(a);
            let y = if self.en.over { 0 } else { self.e_core(b) };
            let long = self.e_close_probe(lim);
            if self.en.over {
                return None;
            }
            let stay = !long && x == a && y == b;
            if stay || most != had {
                let lim = self.e_open_probe(if stay { u64::MAX } else { most });
                let r = self.e_conv_args(a, b, k, mask);
                let dry = self.e_close_probe(lim);
                if self.en.over {
                    return None;
                }
                if !dry {
                    if r {
                        return if i.kind != K_REC && !i.computed() || self.e_probe_yes(a, b, i.kind) { Some(true) } else { None };
                    }
                    break;
                }
            }
            if !long {
                self.en.trial = true;
                let lim = self.e_open_probe(most / 8);
                let r = self.e_conv(x, y);
                let dry = self.e_close_probe(lim);
                self.en.trial = false;
                if self.en.over {
                    return None;
                }
                if !dry {
                    return Some(r);
                }
                self.en.dry += 1;
                break;
            }
            most *= 2
        }
        self.e_set_failed(a, b);
        None
    }
    #[inline(never)]
    fn e_probe_yes(&mut self, a: u32, b: u32, kind: u8) -> bool {
        if kind == K_REC || nd(a).cell | nd(b).cell == 0 && self.computes(a) {
            self.e_follow(a, b, false)
        }
        !self.en.over
    }
    #[inline(always)]
    fn e_def_of(&self, n: u32) -> Option<&'static Info> {
        let h = nd(nd(n).head);
        if h.tag == CONST {
            let i = inf(h.a);
            if i.kind == K_DEF {
                return Some(i);
            }
        }
        None
    }

    // ------------------------------------------------------------------------------------------ successors
    /// Successors both sides show, taken away at once: x + k = y + l is x + (k - m) = y + (l - m). None when a side
    /// shows none.
    #[inline(always)]
    fn e_cancel(&mut self, a: u32, b: u32) -> Option<bool> {
        let (ra, rb) = (nd(a), nd(b));
        if ra.tag != NAT && ra.tag != APP || rb.tag != NAT && rb.tag != APP {
            return None;
        }
        if !self.e_shows(a) || !self.e_shows(b) {
            return None;
        }
        self.e_cancel_(a, b)
    }
    #[inline(always)]
    fn e_shows(&self, n: u32) -> bool {
        let r = nd(n);
        r.tag == NAT
            || r.nargs == 1 && self.e_is_const(r.a, self.en.k.succ_name)
            || r.nargs == 2 && nd(r.b).tag == NAT && self.e_is_const(r.head, self.en.k.add_name)
    }
    #[inline(never)]
    pub(crate) fn e_cancel_(&mut self, a: u32, b: u32) -> Option<bool> {
        let ((x, k), (y, l)) = (self.e_offset(a), self.e_offset(b));
        let big = |x: u32| x != 0 && nd(x).tag == NAT;
        if big(x) || big(y) || k >> 120 != 0 || l >> 120 != 0 {
            let ((x, k), (y, l)) = (self.e_offset_big(a), self.e_offset_big(b));
            if x == 0 && y == 0 {
                return Some(k == l);
            }
            let m = if k.cmp(&l) == std::cmp::Ordering::Greater { l.clone() } else { k.clone() };
            if m.is_zero() {
                return None;
            }
            let (u, v) = (self.e_plus_big(x, k.sub(&m)), self.e_plus_big(y, l.sub(&m)));
            return Some(self.e_conv(u, v));
        }
        if x == 0 && y == 0 {
            return Some(k == l);
        }
        let m = k.min(l);
        if m == 0 {
            return None;
        }
        let (u, v) = (self.e_plus(x, k - m), self.e_plus(y, l - m));
        Some(self.e_conv(u, v))
    }
    /// `e_cancel_` in a round of the long way: both sides show a successor or a number. Of two closed terms Lean's kernel
    /// computes the numbers in them, and may refuse one (127); then `over` is set.
    #[inline(always)]
    pub(crate) fn e_cancel_round(&mut self, a: u32, b: u32) -> Option<bool> {
        let r = self.e_cancel_(a, b);
        if r == Some(true) && nd(a).cell == 0 && nd(b).cell == 0 {
            self.e_follow(a, b, false)
        }
        r
    }
    fn e_offset_big(&self, n: u32) -> (u32, Nat) {
        let (mut x, mut k) = (n, Nat::from_u64(0));
        loop {
            let r = nd(x);
            if let Some(v) = self.e_numeral(x) {
                return (0, k.add(&v));
            }
            if r.tag != APP {
                return (x, k);
            }
            if self.e_is_const(r.a, self.en.k.succ_name) {
                k = k.add(&Nat::from_u64(1));
                x = r.b;
                continue;
            }
            if r.nargs == 2 && nd(r.b).tag == NAT && self.e_is_const(r.head, self.en.k.add_name) {
                k = k.add(&self.ex.natval(r.b));
                x = nd(r.a).b;
                continue;
            }
            return (x, k);
        }
    }
    fn e_plus_big(&mut self, x: u32, k: Nat) -> u32 {
        if k.is_zero() && x != 0 {
            return x;
        }
        let l = self.mk_nat(k);
        if x == 0 {
            l
        } else {
            self.e_add_lit(x, l)
        }
    }

    // ------------------------------------------------------------------------------------------ the long way
    /// Its head never moves.
    fn e_rigid(&self, n: u32) -> bool {
        let r = nd(n);
        match r.tag {
            SORT | PI | LAM | NAT | STR | BYTES => true,
            CELL => r.c == 0,
            APP | CONST => {
                let h = nd(r.head);
                h.tag == CELL && h.c == 0 || h.tag == CONST && matches!(inf(h.a).kind, K_INERT | K_IND | K_CTOR | K_QMK)
            }
            _ => false,
        }
    }
    /// Closed numbers, then the arguments of two spines of one constant that `e_conv_new` does not take: None, go on.
    #[inline(always)]
    fn e_conv_first(&mut self, a: u32, b: u32) -> Option<bool> {
        let (ra, rb) = (nd(a), nd(b));
        // closed numbers are computed, not compared part by part
        if ra.cell == 0
            && rb.cell == 0
            && self.en.k.nat != 0
            && self.e_def_of(a).is_some()
            && self.e_def_of(b).is_some()
        {
            let r = self.e_conv_numbers(a, b);
            if r.is_some() || self.en.over {
                return r;
            }
        }
        // same constant at the head: arguments, before anything else
        if ra.tag == APP && rb.tag == APP && ra.nargs == rb.nargs {
            let (ha, hb) = (nd(ra.head), nd(rb.head));
            if ha.tag == CONST && hb.tag == CONST && ha.a == hb.a && self.e_levels_eq(ha.b, hb.b) {
                let k = nargs(a);
                if k == nargs(b) {
                    return self.e_probe(a, b, k, ha.a);
                }
            }
        }
        None
    }
    /// Two closed definitions: None, they are no numbers, or nothing is said (or `over`).
    #[inline(always)]
    pub(crate) fn e_conv_numbers(&mut self, a: u32, b: u32) -> Option<bool> {
        let t = self.e_type(a);
        if self.en.over || t != self.en.k.nat {
            return None;
        }
        // common successors first: a sum that has no value would give them back one by one
        if let Some(r) = self.e_cancel(a, b) {
            if r {
                self.e_follow(a, b, false)
            }
            return Some(r);
        }
        if let Some((x, y)) = self.e_values(a, b) {
            if x != a || y != b {
                let r = self.e_conv(x, y);
                if r {
                    self.e_follow(a, b, true)
                }
                return Some(r);
            }
        }
        None
    }
    /// What the rules of a round ask of one side: made anew when the side changes, and at no other time.
    #[inline(always)]
    pub(crate) fn e_side_of(&self, n: u32) -> Look {
        let r = nd(n);
        let mut l = Look { is: TAGS[r.tag as usize], w: 0, name: 0, height: 0 };
        if l.is & L_HEAD != 0 {
            let h = nd(r.head);
            if h.tag == CONST {
                let i = inf(h.a);
                // the first word of the record: kind, op, flags, seen
                let w = unsafe { *(i as *const Info as *const u32) };
                let is = KINDS[(w & 0xff) as usize];
                l.name = h.a;
                l.w = w;
                l.is = is;
                l.height = i.height;
                if w & ((I_SHOW as u32) << 16) != 0
                    && (r.nargs == 1 && h.a == self.en.k.succ_name
                        || r.nargs == 2 && h.a == self.en.k.add_name && nd(r.b).tag == NAT)
                {
                    l.is |= L_SHOWS
                }
            } else if h.tag == CELL && h.c == 0 {
                l.is = L_RIGID
            } else {
                l.is = L_MOVES
            }
        } else if r.tag == CELL && r.c != 0 {
            l.is = L_MOVES
        }
        #[cfg(any(audit, shadow, tiny))]
        self.judge_look(n, &l);
        l
    }
    /// Test builds: a look says of node n what the rules say that it stands for, each asked for itself.
    #[cfg(any(audit, shadow, tiny))]
    #[inline(never)]
    fn judge_look(&self, n: u32, l: &Look) {
        let (r, h) = (nd(n), nd(nd(n).head));
        let d = self.e_def_of(n);
        // where `e_core` may run the machine
        let moves = match r.tag {
            PROJ | LET => true,
            CELL => r.c != 0,
            APP if h.tag == CONST => matches!(inf(h.a).kind, K_REC | K_LIFT | K_QIND),
            APP => h.tag != CELL || h.c != 0,
            _ => false,
        };
        let quick = matches!(r.tag, SORT | PI | LAM | NAT | STR | BYTES);
        if (l.is & L_DEF != 0) != d.is_some()
            || (l.is & L_RIGID != 0) != self.e_rigid(n)
            || (l.is & L_SHOWS != 0) != self.e_shows(n)
            || (l.is & L_QUICK != 0) != quick
            || moves && l.is & L_MOVES == 0
            || l.is & L_NOPR != 0 && (!quick || r.tag == LAM)
            || d.map_or(false, |i| l.height != i.height || (l.w >> 8) as u8 != i.op)
        {
            limit("AUDIT: a look at a side says another thing than the rules")
        }
    }
    /// Audit and shadow build: the machine code's look at node n (low half: `is`, then op, flags, seen; high half: the height)
    /// is that of `e_side_of`.
    #[cfg(any(audit, shadow))]
    pub(crate) fn judge_machine_look(&self, n: u32, look: u64) {
        let l = self.e_side_of(n);
        let w = (l.w & !0xff | l.is as u32) as u64;
        if look != w | if l.w == 0 { 0 } else { (l.height as u64) << 32 } {
            limit("AUDIT: the machine code looks at a side in another way")
        }
    }
    /// `e_is_proof` with the look of `n` at hand: the same answers in the same order.
    #[inline(always)]
    pub(crate) fn e_is_proof_look(&mut self, n: u32, l: &Look) -> bool {
        if nd(n).tag == LAM {
            return self.e_is_proof(n);
        }
        if l.is & L_QUICK != 0 {
            return false; // a sort, a pi type, a number, a string or bytes
        }
        if l.name != 0 {
            // `psort` is never zero, and `arity` is under NARGS_MAX when the bit is set, so the byte `nargs` is exact
            if l.w & (S_NOPROP as u32) << 24 != 0 && nd(n).nargs as u16 <= inf(l.name).arity {
                #[cfg(any(audit, shadow, tiny))]
                self.judge_noprop(l.name, n);
                return false;
            }
            let i = self.tele(l.name);
            // the record of a constant that is not there is all zero, and level 0 is Prop
            if i.kind == K_NONE {
                self.e_dead("a constant that is not declared");
                return false;
            }
            if i.psort != PSORT_NONE && nargs(n) <= i.arity as usize {
                return match self.e_zk(i.psort) {
                    1 => true,
                    2 => {
                        if i.arity < NARGS_MAX as u16 {
                            inf_mut(l.name).seen |= S_NOPROP
                        }
                        false
                    }
                    _ => {
                        let ls = self.e_const_sub(nd(n).head, i, 0);
                        let l = self.lv.sub_level(i.psort, ls);
                        self.e_zk(l) == 1
                    }
                };
            }
        }
        // x == n: not a binder chain
        let t = self.e_type(n);
        if self.en.over {
            return false;
        }
        let l = self.e_sort(t);
        !self.en.over && self.e_zk(l) == 1
    }
    /// One door for the runs of the head machine (`e_core`, `e_whnf`, `e_step`): the restore `e_run` did, with only
    /// what is needed. Without a wish `passed` cannot grow, so it is neither read nor cut back; `th` and `sp` can
    /// change and are always restored (`th` only grows, so cutting it back is one store of its length). The deep check
    /// is the two limits of `e_deep` as two branches (the audit build calls `e_deep`).
    #[inline(never)]
    pub(crate) fn e_run_door<const MODE: u8>(&mut self, n: u32) -> u32 {
        #[cfg(audit)]
        self.e_deep();
        #[cfg(not(audit))]
        {
            if self.en.ptop > PMAX {
                limit("too deep")
            }
            if sp_now() < self.en.sp_min {
                limit("too deep")
            }
        }
        let (p0, s0, t0) = (self.en.ptop, self.en.sp, self.en.th.len());
        let r = self.e_run_in::<MODE, false>(n, s0);
        #[cfg(audit)]
        if self.en.th.len() < t0 {
            limit("AUDIT: a run took away terms of the run around it")
        }
        // SAFETY: `th` only grows inside a run, so its length is at least t0; Clo is Copy
        unsafe { self.en.th.set_len(t0) }
        self.en.ptop = p0;
        self.en.sp = s0;
        r
    }
    /// The same door for a run with a wish (`e_run_field`): `passed` may grow and is cut back when the run is over.
    #[inline(never)]
    pub(crate) fn e_run_door_wish(&mut self, n: u32) -> u32 {
        #[cfg(audit)]
        self.e_deep();
        #[cfg(not(audit))]
        {
            if self.en.ptop > PMAX {
                limit("too deep")
            }
            if sp_now() < self.en.sp_min {
                limit("too deep")
            }
        }
        let (p0, s0, t0) = (self.en.ptop, self.en.sp, self.en.th.len());
        let q0 = self.en.passed.len();
        let r = self.e_run_in::<M_FULL, true>(n, s0);
        if self.en.over {
            self.en.passed.truncate(q0)
        }
        #[cfg(audit)]
        if self.en.th.len() < t0 {
            limit("AUDIT: a run took away terms of the run around it")
        }
        // SAFETY: as in `e_run_door`
        unsafe { self.en.th.set_len(t0) }
        self.en.ptop = p0;
        self.en.sp = s0;
        r
    }
    /// The rules after the first look at the arguments, which gave nothing.
    #[inline(always)]
    fn e_conv_loop(&mut self, a: u32, b: u32, la: Look, lb: Look) -> bool {
        // two spines: their arguments were compared in vain, or the heads differ and the rule has nothing to say. Two
        // constants without arguments were not looked at yet
        let tried = nd(a).nargs != 0;
        // a proof is equal to every proof of the same proposition (rule 4, final)
        if self.e_is_proof_look(a, &la) {
            let (t, u) = (self.e_type(a), self.e_type(b));
            return !self.en.over && self.e_conv(t, u);
        }
        // the last forms of both sides (R8)
        let mut past = [(0u32, 0u32); 8];
        past[0] = (a, b);
        self.e_conv_rounds(a, b, la, lb, tried, past, 1, false)
    }
    /// The rounds. `past`: the last forms of both sides, np so far. `on`: in the middle of a round, whose step is counted
    /// and whose heads do not move (`far_on`).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(crate) fn e_conv_rounds(
        &mut self,
        mut a: u32,
        mut b: u32,
        mut la: Look,
        mut lb: Look,
        mut tried: bool,
        mut past: [(u32, u32); 8],
        mut np: usize,
        mut on: bool,
    ) -> bool {
        loop {
            if !on && self.e_tick() {
                return false;
            }
            if !std::mem::replace(&mut on, false) && (la.is | lb.is) & (L_MOVES | L_SHOWS) != 0 {
                let (pa, pb) = (nd(a), nd(b));
                if pa.tag == PROJ
                    && pb.tag == PROJ
                    && pa.b == pb.b
                    && pa.a == pb.a
                    && self.e_find(pa.c) == self.e_find(pb.c)
                {
                    return true;
                }
                let a1 = if la.is & L_MOVES != 0 { self.e_core(a) } else { a };
                let b1 = if lb.is & L_MOVES != 0 { self.e_core(b) } else { b };
                if self.en.over {
                    return false;
                }
                if a1 != a || b1 != b {
                    a = a1;
                    b = b1;
                    if let Some(r) = self.e_same(a, b) {
                        return r;
                    }
                    tried = false;
                    la = self.e_side_of(a);
                    lb = self.e_side_of(b)
                }
                if la.is & lb.is & L_SHOWS != 0 {
                    if let Some(r) = self.e_cancel_round(a, b) {
                        return r;
                    }
                }
            }
            if la.is & lb.is & L_DEF == 0 {
                if (la.is | lb.is) & L_DEF == 0 {
                    break;
                }
                if la.is & L_DEF != 0 && lb.is & L_RIGID != 0 {
                    let w = self.e_whnf(a);
                    if self.en.over {
                        return false;
                    }
                    if w == a {
                        break;
                    }
                    a = w;
                    tried = false;
                    if let Some(r) = self.e_same(a, b) {
                        return r;
                    }
                    la = self.e_side_of(a);
                    if la.is & L_DEF != 0 {
                        break;
                    }
                    continue;
                }
                if lb.is & L_DEF != 0 && la.is & L_RIGID != 0 {
                    let w = self.e_whnf(b);
                    if self.en.over {
                        return false;
                    }
                    if w == b {
                        break;
                    }
                    b = w;
                    tried = false;
                    if let Some(r) = self.e_same(a, b) {
                        return r;
                    }
                    lb = self.e_side_of(b);
                    if lb.is & L_DEF != 0 {
                        break;
                    }
                    continue;
                }
            } else if !tried && la.name == lb.name {
                let k = nargs(a);
                let (x, y) = (nd(nd(a).head), nd(nd(b).head));
                if k == nargs(b) && self.e_levels_eq(x.b, y.b) {
                    if k == 0 {
                        return true;
                    }
                    if let Some(r) = self.e_probe(a, b, k, x.a) {
                        return r;
                    }
                    if self.en.over {
                        return false;
                    }
                }
            }
            tried = false;
            let (x, y) = (a, b);
            // (what is no definition may have an operation, too: nobody asks it)
            let (da, db) = (la.is & L_DEF != 0, lb.is & L_DEF != 0);
            let (oa, ob) = if (la.w | lb.w) & 0xff00 == 0 {
                (0, 0)
            } else {
                (if da { (la.w >> 8) as u8 } else { 0 }, if db { (lb.w >> 8) as u8 } else { 0 })
            };
            let mut moved = false;
            if oa | ob != 0 {
                let r = self.e_ops(a, b, oa, ob, da && db && np < WAIT);
                if self.en.over {
                    return false;
                }
                match r {
                    Ops::Said(r) => return r,
                    Ops::Stuck => break,
                    Ops::Now(x, y) => {
                        moved = x != a || y != b;
                        a = x;
                        b = y
                    }
                }
                if !moved && oa == O_SUB && ob == O_SUB && nargs(a) == 2 && nargs(b) == 2 {
                    if let Some(r) = self.e_two_subs(a, b) {
                        return r;
                    }
                    if self.en.over {
                        return false;
                    }
                }
            }
            if !moved {
                // the side with the higher definition is unfolded, both when they are equal; no definition: -1
                if da && db {
                    let (ha, hb) = (la.height, lb.height);
                    if ha > hb {
                        a = self.e_step_conv(a, hb);
                        if self.en.over {
                            return false;
                        }
                    } else if hb > ha {
                        b = self.e_step_conv(b, ha);
                        if self.en.over {
                            return false;
                        }
                    } else {
                        a = self.e_step_conv(a, u32::MAX);
                        if self.en.over {
                            return false;
                        }
                        b = self.e_step_conv(b, u32::MAX);
                        if self.en.over {
                            return false;
                        }
                    }
                } else if da {
                    a = self.e_step_conv(a, u32::MAX);
                    if self.en.over {
                        return false;
                    }
                } else if db {
                    b = self.e_step_conv(b, u32::MAX);
                    if self.en.over {
                        return false;
                    }
                } else {
                    // neither is a definition: the loop breaks above, so this is not reached
                    a = self.e_step_conv(a, u32::MAX);
                    if self.en.over {
                        return false;
                    }
                    b = self.e_step_conv(b, u32::MAX);
                    if self.en.over {
                        return false;
                    }
                }
                if a == x && b == y {
                    break;
                }
            }
            let (fa, fb) = (self.e_find(a), self.e_find(b));
            if fa == fb {
                return true;
            }
            if a != x {
                la = self.e_side_of(a)
            }
            if b != y {
                lb = self.e_side_of(b)
            }
            if la.is & lb.is & L_QUICK != 0 {
                if let Some(r) = self.e_quick(a, b) {
                    return r;
                }
            }
            // a side that lands on a form the other side has left behind (R8): the eight pairs as two vectors, the
            // ids and the classes compared at once
            let hit = past_hit(&past, fa, fb);
            if hit != 0 {
                if hit == 1 {
                    return true;
                }
                // some form is in a class: the old way, which halves the paths it reads
                for i in 0..8 {
                    let (p, q) = past[i];
                    if p == 0 {
                        break;
                    }
                    if self.e_find(p) == fb || self.e_find(q) == fa {
                        return true;
                    }
                }
            }
            past[np & 7] = (a, b);
            np += 1;
        }
        if self.en.over {
            return false;
        }
        self.e_stuck(a, b)
    }
    /// One unfolding of the head constant, then `core` (`e_step` of `engine_head.rs`), with the table `sc` read and
    /// written through a pointer: the index has SCB bits, and `sc` has `1 << SCB` entries for the whole run
    /// (never resized; `Eng::forget` only zeroes it). Key and floor are one 8-byte word.
    #[inline(always)]
    pub(crate) fn e_step_conv(&mut self, n: u32, floor: u32) -> u32 {
        let i = (n.wrapping_mul(0x9E3779B1) ^ floor.wrapping_mul(0x85EBCA77)) as usize >> (32 - SCB);
        // SAFETY: i < 1 << SCB = self.en.sc.len()
        let p = unsafe { self.en.sc.as_mut_ptr().add(i) as *mut u32 };
        let key = (floor as u64) << 32 | n as u64;
        // SAFETY: the entry has 12 bytes; an unaligned 8-byte read at its start is inside it
        if unsafe { (p as *const u64).read_unaligned() } == key {
            return unsafe { *p.add(2) };
        }
        self.e_step_conv_at(n, floor, p)
    }
    /// The same at the slot `p` of `sc` that `far_step`'s machine code has found empty (its key was not there): the
    /// lookup is not made again.
    #[inline(always)]
    pub(crate) fn e_step_conv_at(&mut self, n: u32, floor: u32, p: *mut u32) -> u32 {
        self.en.floor = floor;
        let x = self.e_run_door::<M_STEP>(n);
        if !self.en.over {
            let key = (floor as u64) << 32 | n as u64;
            // SAFETY: p points at an entry of sc (12 bytes); the 8-byte write covers key and floor, the 4-byte write
            // the answer
            unsafe {
                (p as *mut u64).write_unaligned(key);
                *p.add(2) = x;
            }
        }
        x
    }
    /// Two differences that cannot be computed: (x - k) - l = x - (k + l). None: nothing is said.
    #[cold]
    #[inline(never)]
    fn e_two_subs(&mut self, a: u32, b: u32) -> Option<bool> {
        let ((x, k), (y, l)) = (self.e_sub_norm(a), self.e_sub_norm(b));
        if self.en.over {
            return None;
        }
        if k > 0 && l > 0 {
            if k == l && self.e_conv(x, y) {
                return Some(true);
            }
            if self.en.over {
                return None;
            }
        }
        if (k == 0) != (l == 0) {
            let f = nd(nd(a).head).a;
            let f = self.mk_const(f, 0);
            let (u, v) = if k == 0 {
                let kl = self.e_plus(0, l);
                let g = self.mk_app(f, y);
                (x, self.mk_app(g, kl))
            } else {
                let kl = self.e_plus(0, k);
                let g = self.mk_app(f, x);
                (self.mk_app(g, kl), y)
            };
            if u != a || v != b {
                return Some(self.e_conv(u, v));
            }
        }
        None
    }
    #[inline(always)]
    fn e_number_budget(&self) -> u64 {
        // the audit meets every second number as if it took long, so that the rules for those are asked too
        if cfg!(tiny) || cfg!(audit) && self.en.e_steps() & 1 == 1 {
            4
        } else {
            B_NUM
        }
    }
    /// The operation at the head of n when it has its arguments and nothing more, else 0.
    #[inline(always)]
    fn e_op_of(&self, n: u32) -> u8 {
        match self.e_def_of(n) {
            Some(i) if nargs(n) == if i.op == O_SIZE { 1 } else { 2 } => i.op,
            _ => 0,
        }
    }
    /// The terms a and b are equal, and that was seen without computing them; they are closed, or a recursor stands at
    /// the head. Lean's kernel reduces what a recursor takes apart, opens abbreviations and computes operations before it
    /// looks at arguments, and there it may refuse a number: the same steps, until an operation is computed or arguments
    /// that are equal come first. `over` when there is such a number, and when the look is not done within its budget:
    /// then nobody knows whether there is one, and the plain rules answer the whole question. Else nothing is learned.
    /// `args`: the values of both are equal, and nobody has compared the arguments; Lean's kernel does below a definition
    /// with a height, and so do we, also where such a definition stands only after a step.
    #[cold]
    #[inline(never)]
    pub(crate) fn e_follow(&mut self, a: u32, b: u32, args: bool) {
        #[cfg(audit)]
        if nd(a).range | nd(b).range != 0 {
            limit("AUDIT: a term with a loose variable is followed")
        }
        if !self.en.over {
            let lim = self.e_open_probe(B_FOLLOW);
            self.e_follow_go(a, b, args);
            if self.e_close_probe(lim) {
                self.e_refused()
            }
        }
    }
    fn e_follow_go(&mut self, mut a: u32, mut b: u32, mut args: bool) {
        // to the end of the tower, however high it is
        let mut stepped = false;
        loop {
            if self.e_tick() || a == b || !args && me(a).whnf != 0 && me(b).whnf != 0 {
                return;
            }
            let (oa, ob) = (self.e_op_of(a), self.e_op_of(b));
            if oa != 0 || ob != 0 {
                for (n, op) in [(a, oa), (b, ob)] {
                    if op != 0 && me(n).whnf == 0 && !self.en.over {
                        self.e_nat_node(op, n);
                    }
                }
                return;
            }
            let (x, y) = (nd(nd(a).head), nd(nd(b).head));
            if x.tag == CONST && y.tag == CONST && inf(x.a).kind == K_REC && inf(y.a).kind == K_REC {
                for (n, i) in [(a, inf(x.a)), (b, inf(y.a))] {
                    let at = i.np as usize + i.nm as usize + i.ni as usize;
                    if nargs(n) > at {
                        let mut s = n;
                        for _ in at + 1..nargs(n) {
                            s = nd(s).a
                        }
                        if !self.en.over {
                            self.e_whnf(nd(s).b);
                        }
                    }
                }
                return;
            }
            let (Some(i), Some(j)) = (self.e_def_of(a), self.e_def_of(b)) else {
                // no two definitions any more: what a step has brought in is compared as Lean's kernel goes on to compare
                // it: the fields are read first, then all is asked. That it is equal is known, so only a number that it
                // refuses counts
                if !stepped {
                    return;
                }
                let (c, d) = (self.e_core(a), self.e_core(b));
                if c != d && (c != a || d != b) && !self.en.over {
                    (a, b) = (c, d);
                    continue;
                }
                if c != d && !self.en.over {
                    self.e_conv(a, b);
                }
                return;
            };
            if x.a == y.a && i.height != u32::MAX {
                if !args {
                    return;
                }
                let (k, i) = (nargs(a), self.tele(x.a));
                let proofs = if k <= i.arity as usize { i.pmask } else { 0 };
                if k == nargs(b) && self.e_levels_eq(x.b, y.b) && k > 0 && self.e_conv_args(a, b, k, proofs) {
                    return;
                }
            }
            let (u, v) = (a, b);
            if i.height >= j.height {
                a = self.e_step(a, u32::MAX)
            }
            if j.height >= i.height && !self.en.over {
                b = self.e_step(b, u32::MAX)
            }
            if a == u && b == v {
                return;
            }
            // what stands there now has arguments that nobody has compared
            (args, stepped) = (true, true)
        }
    }
    /// The weak head forms of two closed numbers, unless one of them takes too many steps: such a number is noted and
    /// not tried again.
    fn e_values(&mut self, a: u32, b: u32) -> Option<(u32, u32)> {
        if self.e_failed(a, a) || self.e_failed(b, b) {
            return None;
        }
        let mut r = [0; 2];
        for (i, n) in [a, b].into_iter().enumerate() {
            let lim = self.e_open_probe(self.e_number_budget());
            r[i] = self.e_whnf(n);
            let dry = self.e_close_probe(lim);
            if self.en.over {
                return None;
            }
            if dry {
                self.e_set_failed(n, n);
                return None;
            }
        }
        Some((r[0], r[1]))
    }
    /// Native operations at the heads of a and b (0: none) are computed before anything is unfolded. But a value that
    /// takes long waits while the other side is a definition that can be unfolded (`wait`): both may show the same
    /// parts.
    #[inline(never)]
    fn e_ops(&mut self, mut a: u32, mut b: u32, oa: u8, ob: u8, wait: bool) -> Ops {
        if wait && (oa == 0 || ob == 0) {
            let n = if oa != 0 { a } else { b };
            if !self.e_failed(n, n) {
                let lim = self.e_open_probe(self.e_number_budget());
                let r = self.e_nat_node(oa | ob, n);
                let dry = self.e_close_probe(lim);
                if self.en.over {
                    return Ops::Stuck;
                }
                if !dry {
                    return match r {
                        None => Ops::Now(a, b),
                        Some(STUCK) => Ops::Stuck,
                        Some(r) => {
                            if oa != 0 {
                                Ops::Now(r, b)
                            } else {
                                Ops::Now(a, r)
                            }
                        }
                    };
                }
                self.e_set_failed(n, n)
            }
            let (x, y) = if oa != 0 { (a, self.e_step_conv(b, u32::MAX)) } else { (self.e_step_conv(a, u32::MAX), b) };
            if self.en.over || x != a || y != b {
                return Ops::Now(x, y);
            }
        } else if oa == O_ADD && ob == O_ADD && nargs(a) == 2 && nargs(b) == 2 && self.e_values(a, b).is_none() {
            if self.en.over {
                return Ops::Stuck;
            }
            if let Some(r) = self.e_same_base(a, b) {
                return Ops::Said(r);
            }
        }
        for (n, op) in [(&mut a, oa), (&mut b, ob)] {
            if op == 0 {
                continue;
            }
            if let Some(r) = self.e_nat_node(op, *n) {
                if r == STUCK {
                    return Ops::Stuck;
                }
                *n = r
            }
            if self.en.over {
                return Ops::Stuck;
            }
        }
        Ops::Now(a, b)
    }
    /// Two sums whose values take long: x + u against x + v is u against v, and x + k against x + l is k = l. None: the
    /// two are no such sums.
    #[cold]
    fn e_same_base(&mut self, a: u32, b: u32) -> Option<bool> {
        let (ra, rb) = (nd(a), nd(b));
        if self.e_find(nd(ra.a).b) == self.e_find(nd(rb.a).b) {
            return Some(self.e_conv(ra.b, rb.b));
        }
        let (x, k) = self.e_base(a)?;
        let (y, l) = self.e_base(b)?;
        if self.e_find(x) == self.e_find(y) {
            Some(k == l)
        } else {
            None
        }
    }
    /// n as x + k: what stands on the right of a sum is counted when its value comes quickly.
    fn e_base(&mut self, mut n: u32) -> Option<(u32, Nat)> {
        let mut k = Nat::from_u64(0);
        for _ in 0..64 {
            let r = nd(n);
            if r.nargs == 1 && self.e_is_const(r.a, self.en.k.succ_name) {
                k = k.add(&Nat::from_u64(1));
                n = r.b;
                continue;
            }
            let Some(i) = self.e_def_of(n) else { break };
            if i.op == O_ADD && r.nargs == 2 {
                let Some((v, _)) = self.e_values(r.b, r.b) else { break };
                let Some(v) = self.e_numeral(v) else { break };
                k = k.add(&v);
                n = nd(r.a).b;
                continue;
            }
            // `HAdd.hAdd` and what else is only a name of the operation
            if i.op != 0 || i.height != u32::MAX {
                break;
            }
            let m = self.e_step_conv(n, u32::MAX);
            if m == n || self.en.over {
                break;
            }
            n = m;
        }
        if self.en.over {
            None
        } else {
            Some((n, k))
        }
    }
    /// The native operation at the head of n, when it has its arguments and nothing more.
    fn e_nat_node(&mut self, op: u8, n: u32) -> Option<u32> {
        let r = nd(n);
        let k = nargs(n);
        if op == O_SIZE {
            return if k == 1 { self.e_nat_op(op, r.b, 0) } else { None };
        }
        if k != 2 {
            return None;
        }
        self.e_nat_op(op, nd(r.a).b, r.b)
    }
    #[inline(always)]
    fn e_same(&mut self, a: u32, b: u32) -> Option<bool> {
        if self.e_find(a) == self.e_find(b) {
            return Some(true);
        }
        self.e_quick(a, b)
    }
    /// A literal x against a constructor application y.
    #[inline(always)]
    fn e_lit_ctor(&mut self, x: u32, y: u32) -> bool {
        match self.lit_to_ctor(x) {
            Ok(Some(c)) => self.e_conv(c, y),
            _ => {
                self.e_dead("a literal without its type");
                false
            }
        }
    }
    /// The k arguments of two spines of one head, pairwise, the first one first: one walk over both spines that asks
    /// the classes at once as `e_conv_new` does, no pool for up to `FEW_ARGS` arguments. The same questions in the same
    /// order as `e_conv_args`.
    #[inline(always)]
    fn e_stuck_args(&mut self, a: u32, b: u32, k: usize, mask: u64) -> bool {
        if k == 1 {
            return mask & 1 != 0 || self.e_conv(nd(a).b, nd(b).b);
        }
        if k > FEW_ARGS {
            return self.e_conv_args(a, b, k, mask);
        }
        // the pairs not in one class, the last argument first (m <= k <= FEW_ARGS <= 8)
        let mut q = [[0u32; 4]; 8];
        let (mut m, mut j, mut u, mut v) = (0, k, a, b);
        while j > 0 && u != v {
            let (ru, rv) = (nd(u), nd(v));
            j -= 1;
            if ru.b != rv.b && (mask >> j) & 1 == 0 {
                let (c, d) = (self.e_find(ru.b), self.e_find(rv.b));
                if c != d {
                    q[m & 7] = [ru.b, rv.b, c, d];
                    m += 1
                }
            }
            u = ru.a;
            v = rv.a
        }
        if m == 0 {
            return true;
        }
        // the pair recorded last is the first argument: nothing was united since the walk, c and d are its classes
        let [u, v, c, d] = q[(m - 1) & 7];
        if !self.e_conv_new(u, v, c, d) {
            return false;
        }
        while m > 1 {
            m -= 1;
            let p = q[(m - 1) & 7];
            if !self.e_conv(p[0], p[1]) {
                return false;
            }
        }
        true
    }
    /// Neither side moves.
    pub(crate) fn e_stuck(&mut self, a: u32, b: u32) -> bool {
        let (ra, rb) = (nd(a), nd(b));
        let (ha, hb) = (ra.head, rb.head);
        // two counts are equal when the bytes are, unless both are full (NARGS_MAX: counted the slow way)
        if ra.nargs == rb.nargs && (ra.nargs < NARGS_MAX || nargs(a) == nargs(b)) {
            let ka = if ra.nargs < NARGS_MAX { ra.nargs as usize } else { nargs(a) };
            let (x, y) = (nd(ha), nd(hb));
            let mut mask = 0;
            let same = ha == hb
                || match (x.tag, y.tag) {
                    (CONST, CONST) => x.a == y.a && self.e_levels_eq(x.b, y.b),
                    (PROJ, PROJ) => x.a == y.a && x.b == y.b && self.e_conv(x.c, y.c),
                    _ => false,
                };
            if self.en.over {
                return false;
            }
            if same {
                // no argument: the head alone says it, whatever the mask would be
                if ka == 0 {
                    return true;
                }
                if x.tag == CONST {
                    let i = self.tele(x.a);
                    if ka <= i.arity as usize {
                        mask = i.pmask
                    }
                }
                if self.e_stuck_args(a, b, ka, mask) {
                    return true;
                }
            }
        }
        if self.en.over {
            return false;
        }
        // function eta: the other side must be a function on the same type
        if ra.tag == LAM || rb.tag == LAM {
            let (l, o) = if ra.tag == LAM { (a, b) } else { (b, a) };
            if matches!(nd(o).tag, LAM | SORT | PI | NAT | STR | BYTES) {
                return false;
            }
            let r = nd(l);
            let Some(d) = self.e_dom_of(o) else { return false };
            if d != r.a && !self.e_conv(r.a, d) {
                return false;
            }
            let c = self.mk_cell(r.a, r.cell.max(nd(o).cell) as u32, 0);
            let x = self.e_inst1(r.b, c);
            let y = self.e_apply(o, c);
            return self.e_conv(x, y);
        }
        // literals against constructors
        if ra.tag == NAT || rb.tag == NAT {
            // against `succ y` or `y + k` a literal over 0 has lost its successors in `e_cancel`
            let (x, y) = if ra.tag == NAT { (a, b) } else { (b, a) };
            return self.e_is0(x) && self.e_is0(y);
        }
        if (ra.tag == STR || ra.tag == BYTES) && is_ctor_app(b) {
            return self.e_lit_ctor(a, b);
        }
        if (rb.tag == STR || rb.tag == BYTES) && is_ctor_app(a) {
            return self.e_lit_ctor(b, a);
        }
        // structure eta
        for (x, y) in [(a, b), (b, a)] {
            if !is_ctor_app(x) {
                continue;
            }
            let i = inf(nd(nd(x).head).a);
            let s = inf(i.ind);
            if s.kind != K_IND || s.flags & I_ETA == 0 {
                continue;
            }
            let (t, u) = (self.e_type(x), self.e_type(y));
            if self.en.over {
                return false;
            }
            if !self.e_conv(t, u) {
                if self.en.over {
                    return false;
                }
                continue;
            }
            let k = nargs(x);
            // fields that are proofs are equal as soon as the types are (R7)
            let mask = self.tele(nd(nd(x).head).a).pmask;
            for j in 0..i.nf as usize {
                if mask.checked_shr(i.np as u32 + j as u32).unwrap_or(0) & 1 != 0 {
                    continue;
                }
                let u = e_arg(x, k, i.np as usize + j);
                let v = self.e_proj(i.ind, j as u32, y);
                if !self.e_conv(u, v) {
                    return false;
                }
            }
            return true;
        }
        if self.en.over {
            return false;
        }
        // partial applications of constructors and recursors: compare under one more argument
        for (x, y) in [(a, b), (b, a)] {
            let h = nd(nd(x).head);
            if h.tag != CONST {
                continue;
            }
            let i = inf(h.a);
            let k = nargs(x);
            if i.kind == K_REC && i.flags & (I_K | I_ETA) != 0 && i.nrules != 0 {
                let major = i.np as usize + i.nm as usize + i.ni as usize;
                if k < major {
                    if self.e_partial_rec(x, y, major + 1 - k, x != a) {
                        return true;
                    }
                    if self.en.over {
                        return false;
                    }
                    continue;
                }
            }
            let one = i.kind == K_CTOR && k < i.np as usize + i.nf as usize && inf(i.ind).flags & I_ETA != 0
                || i.kind == K_REC
                    && k == i.np as usize + i.nm as usize + i.ni as usize
                    && (i.flags & I_K != 0 || inf(i.ind).flags & I_ETA != 0);
            if !one {
                continue;
            }
            let Some(d) = self.e_dom_of(x) else {
                if self.en.over {
                    return false;
                }
                continue;
            };
            let Some(e) = self.e_dom_of(y) else {
                if self.en.over {
                    return false;
                }
                continue;
            };
            if d != e && !self.e_conv(d, e) {
                if self.en.over {
                    return false;
                }
                continue;
            }
            let c = self.mk_cell(d, ra.cell.max(rb.cell).max(nd(d).cell) as u32, 0);
            let (u, v) = (self.e_apply(a, c), self.e_apply(b, c));
            return self.e_conv(u, v);
        }
        // a type with one value
        let t = self.e_type(a);
        if self.en.over {
            return false;
        }
        if self.e_unit_like(t) {
            let u = self.e_type(b);
            return !self.en.over && self.e_conv(t, u);
        }
        false
    }
    /// A partial recursor may lack indices or even earlier arguments as
    /// well as the major. Open both telescopes through the major, applying
    /// the same fresh neutral at each step. No expansion proves equality by
    /// itself: the recursor has to reduce and the resulting terms must agree.
    #[cold]
    #[inline(never)]
    fn e_partial_rec(&mut self, mut x: u32, mut y: u32, count: usize, flip: bool) -> bool {
        let mut tx = self.e_type(x);
        if self.en.over {
            return false;
        }
        let mut ty = self.e_type(y);
        for j in 0..count {
            if self.en.over || self.e_tick() {
                return false;
            }
            tx = self.e_whnf(tx);
            if self.en.over || nd(tx).tag != PI {
                return false;
            }
            ty = self.e_whnf(ty);
            if self.en.over || nd(ty).tag != PI {
                return false;
            }
            let (d, e) = (nd(tx).a, nd(ty).a);
            if !self.e_conv(d, e) || self.en.over {
                return false;
            }
            let serial = nd(x).cell.max(nd(y).cell).max(nd(tx).cell).max(nd(ty).cell);
            let v = self.mk_cell(d, serial as u32, 0);
            x = self.mk_app(x, v);
            y = self.mk_app(y, v);
            if j + 1 < count {
                tx = self.e_inst1(nd(tx).b, v);
                if self.en.over {
                    return false;
                }
                ty = self.e_inst1(nd(ty).b, v);
            }
        }
        // The major is a fresh CELL without a value. At a recursor head
        // only its ordinary iota rule can move this application. In
        // particular K still checks the constructor type against the indices.
        let w = self.e_core(x);
        if self.en.over || w == x {
            return false;
        }
        if flip { self.e_conv(y, w) } else { self.e_conv(w, y) }
    }

    /// The domain of a function's type; None: n is no function.
    fn e_dom_of(&mut self, n: u32) -> Option<u32> {
        let t = self.e_type(n);
        if self.en.over {
            return None;
        }
        let t = self.e_whnf(t);
        if self.en.over || nd(t).tag != PI {
            return None;
        }
        Some(nd(t).a)
    }
}
