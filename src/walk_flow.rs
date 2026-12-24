//! The plain version of the comparison (`meet`, `drain`, `spines`, `met` of walk_eq.rs) written by hand for speed. The
//! same pairs in the same order, the same memory of pairs, the same pairs kept for the run, the same limits. What is
//! different is only how it is done:
//! - The arguments of two spines, and the heads of every argument that is a spine itself, are looked at in one loop
//!   without a call. A variable is looked up once and a tag read once.
//! - A pair that waits has its number of arguments and its mask with it. The pair in work stands at one fixed place, so
//!   nothing of it needs a register.
//! - k and l are one word, the binders open in all another: nothing to take apart, and neither can run full (32 bits; a
//!   comparison passes fewer than 2^32 binders, see `slow`).
//! - The limit of pairs is asked when a pair is taken from the stack: a comparison may look at more pairs than before,
//!   by the arguments of the spine in work less one, never at fewer.
//!
//! What bounds each index, and what lies behind it (the audit build asks, `asked`):
//! - `items[sp]`: a test at each of the two writes (`pair`, `f_heads`). A full table is "not known to be equal"; as
//!   every item is a pair counted, the walk before had given up by then. Behind it lies what the linker puts there, so
//!   nothing but a test at the write will do. Read: only below sp, down to the `end` a comparison or a list of slots
//!   began with.
//! - `found[nf]`: a test at the write (`f_kept`). Full: the pair does not wait to be kept for the run, and is compared
//!   as any other. Behind it: `nf` itself.
//! - `memo[h]`: h is a word shifted right by 64 - MEMO_BITS, and the memory has 2^MEMO_BITS places. `seen[place]`: an
//!   ordinary index with the language's test.
//! - `SLOTS[b - i]`, b = off + len + k of an environment, i >= k: i - k < len because closures are well scoped (the
//!   reader rejects a loose variable, every closure is made with its environment); the same argument as in the walk
//!   before. off and len are read when they are asked for: the engine changes both after an environment is made, no
//!   copy of them is kept.
//! - A binder of the comparison, i < k: position t - 1 - i >= the length of the context, because k, l <= t less that
//!   length: all three go up together, and a lookup sets k or l to 0.
//! - Bits of `proofs`: argument n is below 64 there. A spine of 64 or more arguments has the bits 0 unless it is of 64
//!   exactly (`f_heads`), and with the bits 0 none is asked.
//! - `half(i)`: i is a number in the text, below 6; `cur` is the first field and has 12 halves.
//!
//! What each fact of a node means when it is full (the test build `--cfg narrow` has the small numbers, there every one
//! of them is full at once):
//! - `nargs` (full at 255, narrow 4): "so many or more". Read raw only below `NARGS_64` = min(64, full), where it is
//!   exact on both sides (`pair`: the other side has to have the same number; `f_slow`); else `nargs()`, which counts.
//! - `mask` (64 bits, narrow 8): the last bit is "this one or a higher one", and then F_WIDE is set, also after the
//!   variable is bound. With F_WIDE the mask is not read (`f_node`, `f_known`).
//! - `range` (full at 65,535): asked only whether it is 0; a node that would pass the end ends the program (heap.rs).
//! - `work` (full at 255): asked only whether it is at least `WORK`; it decides which pairs are remembered, never an
//!   answer.
//! - `nargs` and `work` before `f_shape`: a quick look whether two nodes can have one shape; full on both sides asks for
//!   nothing.
//! - `Info.pmask` (64 bits, narrow 4): a bit that is missing says "not known to be a proof", and the argument is
//!   compared.
//!
//! What is read here, and who else writes it (all source files looked through). A value someone else can change is read
//! when it is asked for; what is copied is named with the reason.
//! - `Env.off`: made by clo.rs and walk.rs; changed later by engine_type.rs. `Env.len`: the same makers; changed later
//!   by engine_type.rs, and by walk.rs (`argument_at`) and walk_app.rs: the one environment of a spine's domains gets
//!   the length of the next domain, between two comparisons. So nothing that outlives a comparison may name an
//!   environment by its number. NOT copied. (A version before kept `off + len` in the free field `pad`; after such a
//!   change it was old, and `R c c` was accepted for `R b c`.)
//! - `Env.ls`: the same makers; changed later by engine_type.rs (and walk_audit.rs). Not copied. Two environments with
//!   the same ls (`pair`, `f_node`): both read at that moment.
//! - Slots: filled by walk.rs, walk_eq.rs, engine_type.rs, engine_walk.rs, engine_inst.rs (one place), the context's by
//!   clo.rs; moved inside a finished environment by engine_type.rs; replaced by the same term's node by engine_inst.rs.
//!   Not copied beyond one comparison.
//! - During one comparison nobody of these runs but `flat` and `core_at` of walk_eq.rs, into environments that are new:
//!   so `bx`, `by`, the closures in `items` and `cur`, the number of binders `t` (from `chain`, written by clo.rs) and
//!   the keys of `memo` stay true to its end; the next one begins anew (`flow_eq`, `forget`).
//! - Nodes: made by heap.rs and read_fast.rs; later only `c` of applications and constants and the flags F_ARG,
//!   F_CLEAN, F_OK, F_TD (the same two files) are written, which are not read here. Nodes of the engine are dropped
//!   between declarations (heap.rs) and their numbers given out again: `seen` holds nodes of the file only (`f_known`).
//! - `Info.pmask`, `Info.seen`: pair_tele.rs once, and the whole record when a constant is declared or taken back
//!   (env.rs). The bits in an item are of this comparison.
//! - `list_memo`: written by level.rs in one place, never emptied, checked by both keys; level lists are never changed.
//! - The walk's record: `pairs`, `nf`, `round`, `memo` by `walk_eq` and here, `todo` and `sp` not used here; `seen` by
//!   `walk_eq` after a yes. `pairs` is read again after every call.
use super::*;
use crate::shape::{self, one_shape, LEAST, VARS};
use std::arch::x86_64::*;
use std::ptr::{addr_of_mut, null_mut};

/// The machine code of walk_loop.rs answers; the builds that ask more than an answer run the plain version here. The audit
/// build runs both, one after the other (`both_ways`).
const BY_HAND: bool = cfg!(not(any(audit, flow_audit, flow_attack, flow_plain)));
#[cfg(audit)]
static mut HAND: bool = false;
#[inline(always)]
fn by_hand() -> bool {
    #[cfg(audit)]
    return unsafe { HAND };
    #[cfg(not(audit))]
    BY_HAND
}

const LP: u32 = (F_LP as u32) << 24;
/// range, tag, flags of a node in one word: closed and without level parameters if these bits are 0
const OPEN: u32 = 0xffff | LP;
/// Two spines whose heads are the same constant: the last n arguments wait.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Item {
    x: u64, // node below, environment above
    y: u64,
    kl: u64,     // k of x above, k of y below
    t: u64,      // binders open in all, above; the round of the memory below (`now`). These four are the pair's key
    proofs: u64, // bit i: argument i is a proof
    n: u64,      // REST: what is left of the two spines is to be compared too
}
/// cfg flow_small: a table that is full in the first file, for the tests.
const ROOM: usize = if cfg!(flow_small) { 3 } else { PAIRS as usize + 128 };
/// Pairs that may wait to be kept for the run.
const WAIT: usize = if cfg!(flow_small) { 2 } else { STACK };
#[repr(C)]
struct Flow {
    cur: Item,     // first: `half` counts on it
    sp: *mut Item, // up to date for the cold side only
    items: [Item; ROOM],
}
/// Pairs of less work than this are not kept for the run: asking costs more than comparing them. The builds that test
/// keep them all, so that small forged files reach the table.
const KW: u8 = if cfg!(any(tiny, narrow, audit, flow_attack, flow_small)) { 0 } else { 40 };
const NONE: Item = Item { x: 0, y: 0, kl: 0, t: 0, proofs: 0, n: 0 };
const REST: u64 = 1 << 32;
#[cfg(flow_audit)]
pub static mut AGAIN: u32 = 0;
/// The audit compares the pairs one by one with those of the plain version, which has no numbers of shapes.
#[cfg(flow_audit)]
pub static mut NO_SHAPES: bool = false;
static mut FLOW: Flow = Flow { cur: NONE, sp: null_mut(), items: [NONE; ROOM] };
macro_rules! cur {
    ($f:ident) => {
        (*addr_of_mut!(FLOW)).cur.$f
    };
}
/// The old walk makes a pair of what is decided after `again`: the audit counts it.
macro_rules! note {
    () => {
        #[cfg(flow_audit)]
        if AGAIN != 0 {
            w().pairs += 1
        }
    };
}
macro_rules! sp {
    () => {
        (*addr_of_mut!(FLOW)).sp
    };
}
// it uses the macros above
#[path = "walk_loop.rs"]
mod machine;
#[inline(always)]
fn first() -> *mut Item {
    unsafe { addr_of_mut!(FLOW.items) as *mut Item }
}
/// The audit builds: is what is read here what the plain functions read? Variable i of (e, k), `got` is the word read.
/// 0: questions; 1: environments looked through at the entry.
#[cfg(any(audit, flow_audit))]
pub static mut ASKED: [u64; 2] = [0; 2];
#[cfg(any(audit, flow_audit))]
fn as_theirs(e: u32, k: u32, i: u32, t: u64, got: u64) {
    if i >= k && i - k >= env(e).len {
        limit("AUDIT: flow: a variable outside its environment")
    }
    let want = if i < k {
        two(0, over(t) - 1 - i)
    } else {
        let [n, d] = entry(e, i - k);
        two(n, d)
    };
    if got != want {
        limit("AUDIT: flow: a slot read is not the one the plain version reads")
    }
    unsafe { ASKED[0] += 1 }
}
#[cfg(any(audit, flow_audit))]
fn mask_as_theirs(x: u64, k: u32, t: u64) {
    let mut m = nd(x as u32).mask;
    while m != 0 {
        let i = m.trailing_zeros();
        m &= m - 1;
        as_theirs(over(x), k, i, t, unsafe { at(s0(), ends(over(x), k), k, i, t) })
    }
}
/// Every environment that can be reached from (n, e): its length, its end, each slot.
#[cfg(any(audit, flow_audit))]
fn entry_asked(x: u64, t: u64) {
    if x as u32 == 0 {
        return;
    } // a variable of the context: the other word is its cell
    let (mut todo, mut met) = (vec![over(x)], std::collections::HashSet::new());
    while let Some(e) = todo.pop() {
        if e == 0 || !met.insert(e) {
            continue;
        }
        unsafe { ASKED[1] += 1 }
        let v = env(e);
        if unsafe { ends(e, 0) } != v.off + v.len {
            limit("AUDIT: flow: the end of an environment")
        }
        for i in 0..v.len {
            let u = unsafe { at(s0(), ends(e, 0), 0, i, t) };
            as_theirs(e, 0, i, t, u);
            if u as u32 != 0 {
                todo.push(over(u))
            }
        }
    }
}
/// Is there no place left for an item?
#[inline(always)]
fn full(sp: *mut Item) -> bool {
    let no = sp >= unsafe { first().add(ROOM) };
    #[cfg(flow_small)]
    if no {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| eprintln!("FULL"))
    }
    no
}
const _: () = assert!(WAIT <= STACK && MEMO == 1 << MEMO_BITS && std::mem::offset_of!(Flow, cur) == 0);

// a node's id in a register of 64 bits, its fields as distances in `Rec`: every read is one address, base + 8 * id +
// field
const A: usize = 8;
const B: usize = 12;
const HEAD: usize = 20;
const FACTS: usize = 26;
const TAG: usize = 28;
const FLAGS: usize = 29;
const NARGS: usize = 30;
const WORK_AT: usize = 31;
const _: () = assert!(
    std::mem::offset_of!(Rec, a) == A
        && std::mem::offset_of!(Rec, b) == B
        && std::mem::offset_of!(Rec, head) == HEAD
        && std::mem::offset_of!(Rec, range) == FACTS
);
const _: () = assert!(
    std::mem::offset_of!(Rec, tag) == TAG
        && std::mem::offset_of!(Rec, flags) == FLAGS
        && std::mem::offset_of!(Rec, nargs) == NARGS
        && std::mem::offset_of!(Rec, work) == WORK_AT
        && std::mem::size_of::<Rec>() == 32
);
#[inline(always)]
fn off(i: u32) -> usize {
    i as usize
}
const STEP: usize = std::mem::size_of::<Rec>() / NU as usize;
#[inline(always)]
unsafe fn b1(m: usize, n: usize, f: usize) -> u8 {
    *((m + n * STEP + f) as *const u8)
}
#[inline(always)]
unsafe fn w4(m: usize, n: usize, f: usize) -> u32 {
    ((m + n * STEP + f) as *const u32).read_unaligned()
}
/// The number in a register, not folded into every address.
#[inline(always)]
fn opaque(mut x: usize) -> usize {
    unsafe { std::arch::asm!("/* {0} */", inout(reg) x, options(pure, nomem, nostack, preserves_flags)) }
    x
}
/// The number of the slot behind variable 0 of an environment, moved by k local binders: variable i >= k has slot
/// `ends(e, k) - 1 - i`.
#[inline(always)]
unsafe fn ends(e: u32, k: u32) -> u32 {
    let v = env(e);
    v.off + v.len + k
}
#[inline(always)]
unsafe fn slot_at(s: usize, i: u32) -> u64 {
    *((s as *const u64).add(i as usize))
}
/// Variable i of a closure: a slot, or a binder of the running comparison. s: `SLOTS` less one slot, in a register.
#[inline(always)]
unsafe fn at(s: usize, b: u32, k: u32, i: u32, t: u64) -> u64 {
    if i < k {
        return ((t >> 32) - 1 - i as u64) << 32;
    }
    slot_at(s, b.wrapping_sub(i))
}
#[inline(always)]
fn s0() -> usize {
    SLOTS as usize - 8
}
#[inline(always)]
unsafe fn look2(mut x: u64, mut k: u32, t: u64) -> (u64, u32) {
    loop {
        let r = nd(x as u32);
        if r.tag != BVAR {
            return (x, k);
        }
        let v = at(s0(), ends(over(x), k), k, r.a, t);
        #[cfg(any(audit, flow_audit))]
        as_theirs(over(x), k, r.a, t, v);
        x = v;
        k = 0;
    }
}
#[inline(always)]
fn two(n: u32, e: u32) -> u64 {
    n as u64 | (e as u64) << 32
}
#[inline(always)]
unsafe fn put(i: *mut Item, xn: u32, xe: u32, yn: u32, ye: u32) {
    let p = i as *mut u32;
    p.write_volatile(xn);
    p.add(1).write_volatile(xe);
    p.add(2).write_volatile(yn);
    p.add(3).write_volatile(ye);
}
/// The binders open in all, above, and the round of the memory at this moment, below: the last word of a pair's key.
/// Whoever writes a pair takes the round of that moment (`f_slots` changes it in the middle of a comparison).
#[inline(always)]
fn now(t: u64) -> u64 {
    t >> 32 << 32 | w().round as u64
}
/// All pairs in their order, their counters, binders and round, and what each comparison came to: the plain version and
/// the machine code must give the same trace.
#[inline(always)]
pub(super) fn trace(_words: &[u64]) {
    #[cfg(any(audit, flow_trace))]
    unsafe {
        for &w in _words {
            machine::LKE_W_TRACED = _mm_crc32_u64(machine::LKE_W_TRACED, w)
        }
    }
}
/// What was asked twice, by machine code and by the plain version, written when the program ends.
#[cfg(audit)]
fn both_report() {
    extern "C" {
        fn atexit(f: extern "C" fn()) -> i32;
    }
    extern "C" fn print() {
        let (c, q) = (&w().count, unsafe { crate::walk::ASKS });
        eprintln!(
            "audit: both: machine code and plain version agree: comparisons {} yes {} pairs {}; questions new {} yes {} no key {}",
            c[0], c[2], c[1], q[0], q[1], q[2]
        )
    }
    unsafe { atexit(print) };
}
/// The comparison twice from one state, by machine code and by the plain version: the same answer after the same pairs in
/// the same order, and the same pairs to keep for the run. Every comparison of a declaration that is judged is asked here
/// before it is made, the made-up ones of the judge, too.
/// It rests on this: the machine code writes its stack, the memory of pairs (the round is in its key, and the plain run
/// has another), `found` and the trace, nothing else; what lasts longer is written by Rust functions that both runs use.
/// Whoever lets it write a table that lasts must give the plain run a table of its own, or it believes the other's entry.
#[cfg(audit)]
impl Kernel {
    pub(super) fn both_ways(&mut self, x: Cl, y: Cl) {
        if self.audit_skip() {
            return;
        }
        let (w, m) = (w(), self.mark());
        // what the judge changes for its own questions the machine code has as numbers
        let before = (std::mem::replace(&mut w.end, E0), std::mem::replace(&mut w.remember, REMEMBER));
        let [machine, plain] = [true, false].map(|hand| {
            (w.pairs, w.sp, w.nf) = (0, 0, 0);
            // the round is another one each time: counted from the first; where the rounds start again soon, from the start
            if cfg!(tiny) {
                w.round = crate::heap::LAST_ROUND
            }
            w.forget();
            unsafe { (HAND, machine::LKE_W_TRACED, machine::LKE_W_BASE) = (hand, 0, w.round as u64) }
            let yes = self.flow_eq(x, y) && !self.cl.full;
            unsafe { HAND = false }
            self.release(m);
            (yes, w.pairs, unsafe { machine::LKE_W_TRACED }, w.found[..if yes { w.nf } else { 0 }].to_vec())
        });
        (w.end, w.remember) = before;
        if machine != plain {
            limit(&format!(
                "AUDIT: the comparison by machine code and by the plain version: {x:?} {y:?}\n  {machine:x?}\n  {plain:x?}"
            ))
        }
        w.count[0] += 1;
        w.count[1] += plain.1 as u64;
        w.count[2] += plain.0 as u64;
        if w.count[0] == 1 {
            both_report()
        }
    }
}
#[cfg(flow_trace)]
pub(super) fn traced() -> u64 {
    unsafe { machine::LKE_W_TRACED }
}
/// A half of the pair in work: 0 node of x, 1 its environment, 2 and 3 of y, 4 l, 5 k. One narrow read.
#[inline(always)]
unsafe fn half(i: usize) -> u32 {
    (addr_of_mut!(FLOW) as *const u32).add(i).read_volatile()
}
#[inline(always)]
fn even(kl: u64) -> bool {
    over(kl) == kl as u32
}

/// Is the rule switched off? Only in the build for the attack files (cfg flow_attack, BRK=name); everywhere else this
/// is `false` and leaves no code.
#[inline(always)]
pub(super) fn broken(_rule: &str) -> bool {
    #[cfg(flow_attack)]
    {
        return std::env::var("BRK").map_or(false, |b| b.split(',').any(|b| b == _rule));
    }
    #[cfg(not(flow_attack))]
    false
}

impl Kernel {
    /// `walk_eq`. The caller has begun a new round.
    #[inline(always)]
    pub(super) fn flow_eq(&mut self, x: Cl, y: Cl) -> bool {
        unsafe {
            sp!() = first();
            cur!(x) = 0;
            #[cfg(any(audit, flow_audit))]
            if !cfg!(audit) || asks!(self) && !by_hand() {
                entry_asked(word(x), (self.cl.chain.len() as u64) << 32);
                entry_asked(word(y), (self.cl.chain.len() as u64) << 32)
            }
            let (kl, t) = ((x.k as u64) << 32 | y.k as u64, now((self.cl.chain.len() as u64) << 32));
            if by_hand() {
                // Production entry is equal_slow only. Both Kernel::one
                // and the two equal_c sites have already resolved both sides
                // through every BVAR, without passing a local binder. Keep
                // the general lookup for the separate audit entry points.
                if !cfg!(audit) {
                    debug_assert!(kl == 0 && nd(x.n).tag != BVAR && nd(y.n).tag != BVAR);
                    return self.w_first(word(x), word(y), kl, t);
                }
                let ((x, k), (y, l)) = (look2(word(x), over(kl), t), look2(word(y), kl as u32, t));
                return self.w_first(x, y, (k as u64) << 32 | l as u64, t);
            }
            self.f_meet::<true>(word(x), word(y), kl, t) && self.flow(first())
        }
    }
    /// Two closures meet, asked by the cold side: false, or they are equal once what is on the stack is. ROOT: the
    /// first pair of a comparison.
    #[inline(always)]
    unsafe fn f_meet<const ROOT: bool>(&mut self, x: u64, y: u64, kl: u64, t: u64) -> bool {
        if !ROOT && w().pairs >= PAIRS {
            return broken("limit");
        }
        let ((x, k), (y, l)) = (look2(x, over(kl), t), look2(y, kl as u32, t));
        let s = self.pair::<true>(BASE, x as u32, over(x), y as u32, over(y), (k as u64) << 32 | l as u64, t, sp!());
        if s.is_null() {
            return false;
        }
        sp!() = s;
        true
    }
    #[inline(never)]
    unsafe fn f_part(&mut self, x: u64, y: u64, kl: u64, t: u64) -> bool {
        self.f_meet::<false>(x, y, kl, t)
    }
    /// Two closures, both looked up. Null: not known to be equal. Else the new top of the stack: they are equal once
    /// what is on it is. The heads of two spines are compared here, before anything beside them.
    #[inline(always)]
    unsafe fn pair<const COUNT: bool>(
        &mut self,
        m: usize,
        xn: u32,
        xe: u32,
        yn: u32,
        ye: u32,
        kl: u64,
        t: u64,
        sp: *mut Item,
    ) -> *mut Item {
        if COUNT {
            w().pairs += 1;
            trace(&[two(xn, xe), two(yn, ye), kl, now(t).wrapping_sub(machine::LKE_W_BASE)])
        }
        let (r, q) = (off(xn), off(yn));
        'slow: {
            if b1(m, r, TAG) == APP && b1(m, q, TAG) == APP {
                let (hn, gn) = (w4(m, r, HEAD), w4(m, q, HEAD));
                let n = b1(m, r, NARGS);
                let h = off(hn);
                if n >= NARGS_64 || b1(m, h, TAG) != CONST {
                    break 'slow;
                }
                let c = w4(m, h, A);
                if hn == gn {
                    if n != b1(m, q, NARGS) {
                        return null_mut();
                    }
                    if b1(m, h, FLAGS) & F_LP != 0 {
                        let (s, z) = (env(xe).ls, env(ye).ls);
                        if s != z && !self.lists(nd(hn), s, nd(hn), z) {
                            return null_mut();
                        }
                    }
                    // another head is another shape
                    if r != q
                        && b1(m, r, WORK_AT) == b1(m, q, WORK_AT)
                        && b1(m, r, WORK_AT) >= LEAST
                        && Kernel::f_shape(self, two(xn, xe), two(yn, ye), kl, t)
                    {
                        return sp;
                    }
                } else {
                    let g = off(gn);
                    if b1(m, g, TAG) != CONST {
                        break 'slow;
                    }
                    if c != w4(m, g, A) || n != b1(m, q, NARGS) || !self.lists(nd(hn), env(xe).ls, nd(gn), env(ye).ls) {
                        return null_mut();
                    }
                }
                if r == q {
                    if xe == ye && even(kl) {
                        return sp;
                    }
                    sp!() = sp;
                    if self.f_node(two(xn, xe), two(yn, ye), kl, t) {
                        return sp;
                    }
                }
                // argument i is a proof whatever the levels are: equal, because the arguments before it are (conditions
                // 15 to 17)
                let i = &*(opaque(inf(c) as *const Info as usize) as *const Info);
                let proofs = if i.seen & S_TELE != 0 {
                    i.pmask
                } else {
                    let (x, y) = (clo(two(xn, xe), over(kl)), clo(two(yn, ye), kl as u32));
                    let Some(m) = self.rec_first(c, n as usize, x, y) else { return null_mut() };
                    m
                };
                if full(sp) {
                    return if broken("full") { sp } else { null_mut() };
                }
                // written before it is asked for: a pair met before leaves the place free
                put(sp, xn, xe, yn, ye);
                (*sp).kl = kl;
                (*sp).t = now(t);
                (*sp).proofs = proofs;
                (*sp).n = n as u64;
                if b1(m, r, WORK_AT) >= WORK && b1(m, q, WORK_AT) >= WORK && f_met::<true>(sp) {
                    return sp;
                }
                return sp.add(1);
            }
            // a variable of the context against a term that stays what it is
            if (xn == 0) != (yn == 0) {
                let o = r | q;
                let g = b1(m, o, TAG);
                if g != CELL && g != LET && (g != APP || b1(m, off(w4(m, o, HEAD)), TAG) == CONST) {
                    return null_mut();
                }
            }
        }
        sp!() = sp;
        if self.f_slow(two(xn, xe), two(yn, ye), kl, t) {
            sp!()
        } else {
            null_mut()
        }
    }
    /// The level lists of two constants, each read through the substitution of its environment, are equal.
    #[inline(always)]
    fn lists(&mut self, h: &Rec, s: u32, g: &Rec, z: u32) -> bool {
        let a = if h.flags & F_LP == 0 || s == 0 { h.b } else { self.lv.sub_list_known(h.b, s) };
        let b = if g.flags & F_LP == 0 || z == 0 { g.b } else { self.lv.sub_list_known(g.b, z) };
        a == b || self.lists_slow(a, b)
    }
    #[inline(never)]
    fn lists_slow(&mut self, a: LevelsId, b: LevelsId) -> bool {
        self.lv.eq_lists(a, b)
    }
    /// Compare what waits above `end`, the last one first.
    #[inline(always)]
    unsafe fn flow(&mut self, end: *mut Item) -> bool {
        let m = opaque(BASE);
        let mut sp = sp!();
        while sp != end {
            if w().pairs > PAIRS {
                return broken("limit");
            }
            #[cfg(audit)]
            asked::that(sp > end && !(sp > first().add(ROOM)), "the stack of the walk");
            sp = sp.sub(1);
            let p = (*sp).proofs;
            sp = if p == 0 { self.args::<false>(m, sp, p) } else { self.args::<true>(m, sp, p) };
            if sp.is_null() {
                if broken("undecided") {
                    sp = first();
                    break;
                }
                return false;
            }
        }
        sp!() = sp;
        true
    }
    #[inline(never)]
    unsafe fn flow_inner(&mut self, end: *mut Item) -> bool {
        if by_hand() {
            return self.w_loop(end);
        }
        self.flow(end)
    }
    /// The pair at the top of the stack is taken: its arguments, from the last to the first.
    #[inline(always)]
    unsafe fn args<const MASK: bool>(&mut self, m: usize, mut sp: *mut Item, proofs: u64) -> *mut Item {
        _mm256_storeu_si256(addr_of_mut!(cur!(x)) as *mut __m256i, _mm256_loadu_si256(sp as *const __m256i));
        cur!(n) = (*sp).n;
        let mut n = (*sp).n as u32 as usize;
        let s = opaque(s0());
        let (mut a, mut b) = (off(half(0)), off(half(2)));
        let (bx, by) = (ends(half(1), half(5)), ends(half(3), half(4)));
        loop {
            n -= 1;
            #[cfg(flow_audit)]
            {
                AGAIN = 0
            }
            #[cfg(any(audit, flow_audit))]
            for (e, k, b, r) in [(half(1), half(5), bx, a), (half(3), half(4), by, b)] {
                let v = nd((w4(m, r, B)) as u32);
                if v.tag == BVAR {
                    as_theirs(e, k, v.a, cur!(t), at(s, b, k, v.a, cur!(t)))
                }
            }
            #[cfg(audit)]
            {
                asked::args(cur!(x), half(5), w4(m, a, B));
                asked::args(cur!(y), half(4), w4(m, b, B));
                asked::that(
                    b1(m, a, TAG) == APP && b1(m, b, TAG) == APP && (!MASK || n < 64),
                    "an argument outside its spine",
                );
            }
            'arg: {
                if MASK && proofs >> n & 1 != 0 {
                    break 'arg;
                }
                let (mut xn, mut yn) = (w4(m, a, B), w4(m, b, B));
                let (c, d) = (off(xn), off(yn));
                let (xe, ye, kl);
                if b1(m, c, TAG) != BVAR {
                    if b1(m, d, TAG) != BVAR {
                        if c == d && (w4(m, c, FACTS) & OPEN == 0 || half(1) == half(3) && half(4) == half(5)) {
                            break 'arg;
                        }
                        (xe, ye, kl) = (half(1), half(3), cur!(kl));
                    } else {
                        let mut v = at(s, by, half(4), w4(m, d, A), cur!(t));
                        if b1(m, off(v as u32), TAG) == BVAR {
                            v = self.again(v)
                        }
                        (yn, ye) = (v as u32, over(v));
                        (xe, kl) = (half(1), (half(5) as u64) << 32);
                        if xn == yn && (xe == ye && kl == 0 || w4(m, c, FACTS) & OPEN == 0) {
                            note!();
                            break 'arg;
                        }
                    }
                } else {
                    let mut u = at(s, bx, half(5), w4(m, c, A), cur!(t));
                    if b1(m, d, TAG) == BVAR {
                        let mut v = at(s, by, half(4), w4(m, d, A), cur!(t));
                        if u == v {
                            break 'arg;
                        }
                        if b1(m, off(v as u32), TAG) == BVAR {
                            v = self.again(v)
                        }
                        (yn, ye, kl) = (v as u32, over(v), 0);
                    } else {
                        (ye, kl) = (half(3), half(4) as u64);
                    }
                    if b1(m, off(u as u32), TAG) == BVAR {
                        u = self.again(u)
                    }
                    (xn, xe) = (u as u32, over(u));
                    if xn == yn && (xe == ye && kl == 0 || xn != 0 && w4(m, off(xn), FACTS) & OPEN == 0) {
                        note!();
                        break 'arg;
                    }
                }
                sp = self.pair::<true>(m, xn, xe, yn, ye, kl, cur!(t), sp);
                if sp.is_null() {
                    return sp;
                }
            }
            if n == 0 {
                break;
            }
            (a, b) = (off(w4(m, a, A)), off(w4(m, b, A)));
        }
        if cur!(n) >= REST {
            sp!() = sp;
            return if self.f_part(with(cur!(x), w4(m, a, A)), with(cur!(y), w4(m, b, A)), cur!(kl), cur!(t)) {
                sp!()
            } else {
                null_mut()
            };
        }
        sp
    }
    /// A slot that holds a variable again: looked up to the end. Where the other side is the same then, no pair is made
    /// of it.
    #[cold]
    #[inline(never)]
    unsafe fn again(&mut self, u: u64) -> u64 {
        #[cfg(flow_audit)]
        {
            AGAIN += 1
        }
        look2(u, 0, cur!(t)).0
    }
    /// All pairs that are not two spines of constants; variables are looked up.
    #[inline(never)]
    unsafe fn f_slow(&mut self, mut x: u64, mut y: u64, kl: u64, mut t: u64) -> bool {
        let (mut k, mut l) = (over(kl), kl as u32);
        loop {
            let (mut r, mut q) = (nd(x as u32), nd(y as u32));
            // two applications whose heads are constants: nothing is opened, and they are the common kind
            if r.tag == APP && q.tag == APP {
                let (hf, hg) = (nd(r.head), nd(q.head));
                if hf.tag == CONST && hg.tag == CONST {
                    if x == y && k == l {
                        return true;
                    }
                    let kl = (k as u64) << 32 | l as u64;
                    if r.nargs < NARGS_64 {
                        let s = self.pair::<false>(BASE, x as u32, over(x), y as u32, over(y), kl, t, sp!());
                        if s.is_null() {
                            return false;
                        }
                        sp!() = s;
                        return true;
                    }
                    if x as u32 == y as u32 && self.f_node(x, y, kl, t) {
                        return true;
                    }
                    return self.f_heads(x, y, kl, t);
                }
            }
            // a head that is no constant, or a `let`: opened first
            if r.tag == LET || r.tag == APP && nd(r.head).tag != CONST {
                let (cw, ck) = self.core_at(x, k, over(t));
                if cw != x && self.below(clo(cur!(x), over(cur!(kl))), clo(x, k)) {
                    return false;
                }
                (x, k, r) = (cw, ck as u32, nd(cw as u32));
            }
            if q.tag == LET || q.tag == APP && nd(q.head).tag != CONST {
                let (cw, ck) = self.core_at(y, l, over(t));
                if cw != y && self.below(clo(cur!(x), over(cur!(kl))), clo(y, l)) {
                    return false;
                }
                (y, l, q) = (cw, ck as u32, nd(cw as u32));
            }
            if x == y && k == l {
                return true;
            }
            if r.tag != q.tag {
                return (x as u32 == 0 || y as u32 == 0) && self.same_var(clo(x, k), clo(y, l));
            }
            let kl = (k as u64) << 32 | l as u64;
            match r.tag {
                APP => {
                    let (hf, hg) = (nd(r.head), nd(q.head));
                    if hf.tag == CONST && hg.tag == CONST && r.nargs < NARGS_64 {
                        let s = self.pair::<false>(BASE, x as u32, over(x), y as u32, over(y), kl, t, sp!());
                        if s.is_null() {
                            return false;
                        }
                        sp!() = s;
                        return true;
                    }
                    if x as u32 == y as u32 && self.f_node(x, y, kl, t) {
                        return true;
                    }
                    return self.f_heads(x, y, kl, t);
                }
                CONST => return r.a == q.a && self.same_list(r.b, env(over(x)).ls, q.b, env(over(y)).ls),
                SORT => {
                    let (a, b) = (self.lv.sub_level(r.a, env(over(x)).ls), self.lv.sub_level(q.a, env(over(y)).ls));
                    return self.lv.eq(a, b);
                }
                LAM | PI => {
                    if x as u32 == y as u32 && self.f_node(x, y, kl, t) {
                        return true;
                    }
                    // two nodes of one shape
                    if x as u32 != y as u32 && r.work == q.work && r.work >= LEAST && Kernel::f_shape(self, x, y, kl, t) {
                        return true;
                    }
                    let (a, b) = (with(x, r.a), with(y, q.a));
                    if !(a as u32 == b as u32 && (a == b && k == l || facts(a as u32) & OPEN == 0)
                        || self.f_part(a, b, kl, t))
                    {
                        return false;
                    }
                    // no carry: a binder passed is a node of 32 bytes on both sides, and no pair is passed twice
                    // without being counted
                    if k >= LOCALS || l >= LOCALS || over(t) >= LOCALS {
                        return false;
                    }
                    (x, y, k, l, t) = (with(x, r.b), with(y, q.b), k + 1, l + 1, t + (1 << 32));
                }
                PROJ => {
                    if x as u32 == y as u32 && self.f_node(x, y, kl, t) {
                        return true;
                    }
                    if r.a != q.a || r.b != q.b {
                        return false;
                    }
                    (x, y) = (with(x, r.c), with(y, q.c));
                }
                // a literal, a cell: the same one or nothing is known
                _ => return x as u32 == y as u32 && self.f_node(x, y, kl, t),
            }
            (x, k) = look2(x, k, t);
            (y, l) = look2(y, l, t);
            if x == y && k == l {
                return true;
            }
        }
    }
    /// Two spines where a head is no constant, or the spines are long. The heads are opened.
    #[inline(never)]
    unsafe fn f_heads(&mut self, x: u64, y: u64, kl: u64, t: u64) -> bool {
        let ((f, n), (g, m)) = (Self::head_of(clo(x, over(kl)), over(t)), Self::head_of(clo(y, kl as u32), over(t)));
        let (hf, hg) = (nd(f.n), nd(g.n));
        if n != m || hf.tag != hg.tag {
            return false;
        }
        let mut proofs = 0;
        // a head behind a variable: its own arguments are compared when both spines are done with
        let (nx, ny) = (nargs(x as u32), nargs(y as u32));
        let mut rest = n != nx || n != ny;
        if hf.tag == CONST {
            if hf.a != hg.a || !self.same_list(hf.b, env(f.e).ls, hg.b, env(g.e).ls) {
                return false;
            }
            // the bits belong to the n arguments of the whole spine; the last `less` of them stand here
            let Some(m) = self.rec_first(hf.a, n, clo(x, over(kl)), clo(y, kl as u32)) else { return false };
            if n <= 64 {
                proofs = m
            }
        } else if hf.tag == NIL {
            if f != g {
                return false;
            }
        } else {
            rest = true;
        }
        let less = nx.min(ny);
        if n <= 64 {
            proofs >>= n - less
        } // argument i of what stands here is argument n - less + i of all
        let sp = sp!();
        if full(sp) {
            return broken("full");
        }
        *sp = Item { x, y, kl, t: now(t), proofs, n: less as u64 | if rest { REST } else { 0 } };
        if nd(x as u32).work >= WORK
            && nd(y as u32).work >= WORK
            && (if rest { f_met::<false>(sp) } else { f_met::<true>(sp) })
        {
            return true;
        }
        sp!() = sp.add(1);
        true
    }
    /// Equal closures before constructing an Asked key. Called after both
    /// lookups. A zero node is a position, not a closed term. The ordinary
    /// comparison handles all cases of doubt, including conservative masks.
    #[inline(always)]
    pub(crate) unsafe fn same_inputs(x: u64, y: u64) -> bool {
        let (a, b) = (x as u32, y as u32);
        if a == 0 || b == 0 {
            return false;
        }
        if a != b {
            // The shape table contains exact words, not hashes. Only
            // permanent file nodes are eligible. A zero word is unknown.
            // Compare each loose variable by its rank below, as in f_shape.
            if (a | b) >= E0 {
                return false;
            }
            let key = *entry_of(shape::SH, a);
            if key == 0 || key != *entry_of(shape::SH, b) {
                return false;
            }
        }
        let (p, q) = (nd(a), nd(b));
        let flags = p.flags | q.flags;
        if flags & F_WIDE != 0 {
            return false;
        }
        if flags & F_LP != 0 && env(over(x)).ls != env(over(y)).ls {
            return false;
        }
        // Identical terms or one shape: identical loose variables by rank.
        // Each set bit denotes an in-bounds slot (k = l = 0 here).
        if p.mask.count_ones() != q.mask.count_ones() {
            return false;
        }
        p.mask == 0 || Self::slot_pairs_eq(p.mask, q.mask, s0(), ends(over(x), 0), ends(over(y), 0))
    }

    /// Two different nodes: the same term, because they have one shape (`shape.rs`), the same level parameters, and
    /// variables that stand for the same things in the same order? False: nothing is known.
    /// The cheap tests are asked first, before any register is saved: a call they end costs no push and no pop. The
    /// variables are compared before `one_shape`, which may make shapes: a call that ends on a variable ends without
    /// them, and a later call that asks for the node makes the same shape then (its number is the key's place, not the
    /// order). The audit builds ask for the shapes first, so that they judge as many of them as before.
    #[inline(never)]
    unsafe extern "C" fn f_shape(k: *mut Kernel, x: u64, y: u64, kl: u64, t: u64) -> bool {
        let _this = the_kernel(k);
        let (xn, yn) = (x as u32, y as u32);
        // the engine's nodes are dropped and their numbers given out again; the audit build forgets the shapes with them
        #[cfg(not(audit))]
        let end = E0;
        #[cfg(audit)]
        let end = w().end;
        if xn >= end || yn >= end {
            return false;
        }
        #[cfg(audit)]
        _this.shape_crosswise(x, y, kl, t);
        let (r, q) = (nd(xn), nd(yn));
        let (m, o) = (r.mask, q.mask);
        #[cfg(flow_audit)]
        if NO_SHAPES {
            return false;
        }
        // open, as many variables, and what a key can hold. The flags are read first, with the masks, so that the
        // two addresses are dead before the counts: the counts then fit in caller-saved registers and the usual
        // path saves nothing
        let fl = r.flags | q.flags;
        if fl & F_WIDE != 0 && !broken("sh_wide") {
            return false;
        }
        let c = m.count_ones();
        if c != o.count_ones() {
            return false;
        }
        if c.wrapping_sub(1) >= VARS && (c == 0 || !broken("sh_count")) {
            return false;
        }
        if fl & F_LP != 0 && env(over(x)).ls != env(over(y)).ls && !broken("sh_levels") {
            return false;
        }
        Self::f_shape_open(x, y, kl, t, m, o)
    }
    /// The rest of `f_shape` (its own frame: the cheap tests above save no register). The variables are compared
    /// first: `m` and `o` are the masks of x and y, with the same number of bits, 1 to VARS. `z` is `s0()`; the slot
    /// of variable i of x is `slot_at(z, bx - i)`, and `px = z + 8 bx` is the slot of variable 0.
    #[inline(never)]
    unsafe fn f_shape_open(x: u64, y: u64, kl: u64, t: u64, mut m: u64, mut o: u64) -> bool {
        let (k, l) = (over(kl), kl as u32);
        let (bx, by) = (ends(over(x), k), ends(over(y), l));
        let z = opaque(s0());
        let this = the_kernel(KERNEL_AT);
        #[cfg(any(audit, flow_audit))]
        {
            if !one_shape(x as u32, y as u32, this.facts.done) {
                return false;
            }
            mask_as_theirs(x, over(kl), t);
            mask_as_theirs(y, kl as u32, t)
        }
        // no binder passed: every variable is a slot
        if kl == 0 && !broken("sh_last") && !broken("sh_vars") {
            if !Self::slot_pairs_eq(m, o, z, bx, by) {
                return false;
            }
        } else {
            // binders passed: variable i < k (j < l) is a binder of the comparison, the rest are slots. Bits are
            // taken lowest first, so once both are at or above k and l, every later one is a slot too: the bounds
            // are asked once here, not for every variable.
            loop {
                let (i, j) = (m.trailing_zeros(), o.trailing_zeros());
                if i >= k && j >= l {
                    break;
                }
                m &= m - 1;
                o &= o - 1;
                let a = if i < k { ((t >> 32) - 1 - i as u64) << 32 } else { slot_at(z, bx.wrapping_sub(i)) };
                let b = if j < l { ((t >> 32) - 1 - j as u64) << 32 } else { slot_at(z, by.wrapping_sub(j)) };
                if a != b
                    && !broken(if m == 0 { "sh_last" } else { "sh_vars" })
                    && !(broken("sh_local") && (i < k || j < l))
                {
                    return false;
                }
                if m == 0 {
                    break;
                }
            }
            if m != 0 && !Self::slot_pairs_eq(m, o, z, bx, by) {
                return false;
            }
        }
        #[cfg(not(any(audit, flow_audit)))]
        if !one_shape(x as u32, y as u32, this.facts.done) {
            return false;
        }
        #[cfg(audit)]
        this.shape_asked(x, y, kl, t);
        true
    }
    /// Compare the slots of the variables named by the bits of m and o, lowest bit first: slot bx - i of x with
    /// slot by - j of y. z is `s0()`, so `px = z + 8 bx` is the slot of variable 0 of x. True when every pair is
    /// equal. m and o have the same number of bits, at least one. Every index is below the end of its environment
    /// (closures are well scoped: i - k < len), so every load is inside SLOTS. The loop holds m, o, px, py in
    /// registers and negates the bit numbers instead of subtracting them from the bounds; the bounds themselves are
    /// not read again. The build for the attack files keeps the Rust loop, where `broken` can switch a check off.
    #[inline(always)]
    unsafe fn slot_pairs_eq(mut m: u64, mut o: u64, z: usize, bx: u32, by: u32) -> bool {
        #[cfg(flow_attack)]
        {
            loop {
                let (i, j) = (m.trailing_zeros(), o.trailing_zeros());
                m &= m - 1;
                o &= o - 1;
                if slot_at(z, bx.wrapping_sub(i)) != slot_at(z, by.wrapping_sub(j))
                    && !broken(if m == 0 { "sh_last" } else { "sh_vars" })
                {
                    return false;
                }
                if m == 0 {
                    return true;
                }
            }
        }
        #[cfg(not(flow_attack))]
        {
            let (px, py) = (z.wrapping_add((bx as usize) << 3), z.wrapping_add((by as usize) << 3));
            let r: u8;
            std::arch::asm!(
                "xor {r}, {r}",
                "2:",
                "tzcnt {i}, {m}",
                "tzcnt {j}, {o}",
                "neg {i}",
                "neg {j}",
                "mov {a}, [{px} + {i}*8]",
                "cmp {a}, [{py} + {j}*8]",
                "jne 4f",
                "blsr {m}, {m}",
                "blsr {o}, {o}",
                "jnz 2b",
                "mov {r}, 1",
                "4:",
                i = out(reg) _,
                j = out(reg) _,
                a = out(reg) _,
                m = inout(reg) m,
                o = inout(reg) o,
                px = in(reg) px,
                py = in(reg) py,
                r = out(reg_byte) r,
                options(nostack, readonly),
            );
            r != 0
        }
    }
    /// Questions the walk does not ask, most of them wrong: each child of one node against each of the other, in the same
    /// environments, which are long enough for a child. What is said yes to is judged as every yes (`shape_asked`).
    #[cfg(audit)]
    unsafe fn shape_crosswise(&mut self, x: u64, y: u64, kl: u64, t: u64) {
        static mut INSIDE: bool = false;
        let (r, q) = (nd(x as u32), nd(y as u32));
        if INSIDE || r.tag != APP || q.tag != APP {
            return;
        }
        INSIDE = true;
        for a in [r.a, r.b] {
            for b in [q.a, q.b] {
                if a != b && nd(a).tag != BVAR && nd(b).tag != BVAR {
                    shape::judge::COUNT[4] += 1;
                    if Kernel::f_shape(self, two(a, over(x)), two(b, over(y)), kl, t) {
                        shape::judge::COUNT[5] += 1
                    }
                }
            }
        }
        INSIDE = false;
    }
    /// A yes of `f_shape`: the trees walked side by side, each variable read as the plain version reads it.
    #[cfg(audit)]
    unsafe fn shape_asked(&mut self, x: u64, y: u64, kl: u64, t: u64) {
        let Some(vars) = shape::judge::variables(x as u32, y as u32) else { return };
        let Some(vars) = vars else { limit("AUDIT: shape: yes, but the two trees are different") };
        let theirs = |x: u64, k: u32, i: u32| {
            if i < k {
                two(0, over(t) - 1 - i)
            } else {
                let [n, e] = entry(over(x), i - k);
                two(n, e)
            }
        };
        for (i, j) in vars {
            if theirs(x, over(kl), i) != theirs(y, kl as u32, j) {
                limit("AUDIT: shape: yes, but a variable stands for something else")
            }
        }
        shape::judge::COUNT[3] += 1;
    }
    /// The same node in two environments: equal if every variable it reads and its level parameters are. False: nothing
    /// is known, and nothing of this attempt is kept.
    #[inline(never)]
    unsafe fn f_node(&mut self, x: u64, y: u64, kl: u64, t: u64) -> bool {
        let r = nd(x as u32);
        if x as u32 == 0 || r.flags & F_LP != 0 && env(over(x)).ls != env(over(y)).ls {
            return false;
        }
        // the mask is not exact, also of a node that binds more than 64 variables itself. The range is: a closed node reads
        // no environment, any other one is walked through
        if r.flags & F_WIDE != 0 {
            return r.range == 0;
        }
        let mut m = r.mask;
        let (k, l) = (over(kl), kl as u32);
        let (bx, by) = (ends(over(x), k), ends(over(y), l));
        #[cfg(any(audit, flow_audit))]
        {
            mask_as_theirs(x, k, t);
            mask_as_theirs(y, l, t)
        }
        while m != 0 {
            let i = m.trailing_zeros();
            if at(s0(), bx, k, i, t) != at(s0(), by, l, i, t) {
                return self.f_slots(x, y, kl, t, m);
            }
            m &= m - 1;
        }
        true
    }
    #[inline(never)]
    unsafe fn f_slots(&mut self, x: u64, y: u64, kl: u64, t: u64, mut m: u64) -> bool {
        crate::tables::deep();
        // the pair in work stays what it is
        let keep = (*addr_of_mut!(FLOW)).cur;
        let (end, nf) = (sp!(), w().nf);
        let (k, l) = (over(kl), kl as u32);
        let mut ok = true;
        while m != 0 && ok {
            let i = m.trailing_zeros();
            m &= m - 1;
            let (a, b) = (at(s0(), ends(over(x), k), k, i, t), at(s0(), ends(over(y), l), l, i, t));
            // whose variables they are
            (cur!(x), cur!(kl)) = (x, kl);
            ok = a == b || self.f_part(a, b, 0, t) && self.flow_inner(end);
        }
        if !ok {
            sp!() = end;
            if !broken("kept_part") {
                w().nf = nf
            }
            if !broken("takeback") {
                w().forget()
            }
        }
        (*addr_of_mut!(FLOW)).cur = keep;
        ok
    }
}
#[inline(always)]
fn facts(n: u32) -> u32 {
    unsafe { w4(BASE, off(n), FACTS) }
}
/// Was this pair of spines met before, in this comparison under the same binders or anywhere in this run (`f_known`)?
/// If not it counts as met now. The first pair of a comparison is not asked for.
#[inline(never)]
unsafe fn f_met<const KEEP: bool>(i: *const Item) -> bool {
    let w = w();
    #[cfg(audit)]
    let remember = w.remember;
    #[cfg(not(audit))]
    let remember = REMEMBER;
    if w.pairs <= remember {
        return false;
    }
    let (x, y, kl) = ((*i).x, (*i).y, (*i).kl);
    let m = w.memo.get_unchecked_mut(memo_place(x, y));
    let t = (*i).t;
    let t1 = if broken("top") { 0 } else { t >> 32 << 32 } | if broken("round") { 7 } else { t as u32 as u64 };
    if m[0] == x && m[1] == y && (m[2] == kl || broken("binders")) && m[3] == t1 {
        return true;
    }
    *m = [x, y, kl, t1];
    // something is left of the two spines: not asked of the run
    KEEP && (KW == 0 || nd(x as u32).work.max(nd(y as u32).work) >= KW) && f_kept(i)
}
/// Was this pair found equal before in this run? If not it waits in `found` until the comparison says yes.
#[inline(never)]
unsafe fn f_kept(i: *const Item) -> bool {
    let w = w();
    let Some(key) = f_known((*i).x, (*i).y, (*i).kl, (*i).t) else { return false };
    if w.seen[place(&key)] == key {
        return true;
    }
    if w.nf < WAIT {
        w.found[w.nf] = key;
        w.nf += 1;
    }
    false
}
/// As `shift`: the lowest position, as the word of a slot; None: a slot that is no plain variable, or not in step.
#[inline(always)]
unsafe fn f_shift(b: u32, k: u32, mut m: u64, t: u64) -> Option<u64> {
    if m == 0 {
        return Some(0);
    }
    let s = opaque(s0());
    let i = m.trailing_zeros();
    // a plain variable is the word position << 32; position + number of the variable is the same for all
    let p = at(s, b, k, i, t);
    if p as u32 != 0 && !broken("kept_value") {
        return None;
    }
    let sum = p + ((i as u64) << 32);
    m &= m - 1;
    while m != 0 {
        let j = m.trailing_zeros();
        m &= m - 1;
        if at(s, b, k, j, t) + ((j as u64) << 32) != sum && !broken("kept_step") {
            return None;
        }
    }
    Some(p)
}
/// The key of a pair whose answer is the same in every context, as `known`.
#[inline(always)]
unsafe fn f_known(x: u64, y: u64, kl: u64, t: u64) -> Option<[u64; 2]> {
    let (r, q) = (nd(x as u32), nd(y as u32));
    #[cfg(not(audit))]
    let end = E0;
    // a cell stands for one place of the context; the file has none
    #[cfg(audit)]
    let end = if r.cell | q.cell != 0 { 0 } else { w().end };
    if (r.flags | q.flags) & F_WIDE != 0 && !broken("kept_wide") || x as u32 >= end || y as u32 >= end {
        return None;
    }
    #[cfg(any(audit, flow_audit))]
    {
        mask_as_theirs(x, over(kl), t);
        mask_as_theirs(y, kl as u32, t)
    }
    let p = f_shift(ends(over(x), over(kl)), over(kl), r.mask, t)?;
    if f_shift(ends(over(y), kl as u32), kl as u32, q.mask, t)? != p && !broken("kept_place") {
        return None;
    }
    let ls = |x: u64, r: &Rec| if r.flags & F_LP != 0 && !broken("kept_levels") { env(over(x)).ls } else { 0 };
    Some([x as u32 as u64 | y << 32, ls(x, r) as u64 | (ls(y, q) as u64) << 32])
}
