//! Engine: instantiation as one loop. It answers what `e_sub` answers in `engine_inst.rs`, node for node, for nodes
//! without F_WIDE; those with it, and bodies too deep for the mask, stay with `e_sub`. The loop is written by hand
//! because its price is the price of an open check: no call, no saved register, a word read once. What is rare goes
//! back to Rust with a code and comes in again (`l_rare`): a table that is full, beta, projections, lets, a binder that
//! is not there yet, levels put in for the first time.
//!
//! The stack (`STACK`) holds arguments that wait to be read, functions that wait for an argument, and frames; a frame
//! ends with an odd word, the others are nodes. Registers: r8 nodes (the record of rbx is at r8 + 8 * rbx), r9 address
//! of variable 0, r10 the stack's top, r11 slots of the engine's table - 1, r12 the file's table, r13 binders passed,
//! r14 the memo, r15 = binders << 32 (in the context: address of variable 0's cell), rdx a file node has neither of
//! these bits, rdi the engine's table; rbx the node, rbp the function so far or the answer; rax, rcx, rsi free.
//!
//! What makes the answer right; each was tested with a planted error:
//!  1. The loop reads no node with F_WIDE. So in what it reads a mask is exact and every variable is under 63: a
//!     changed node lies under at most DMAX + 1 binders, or it changes for its levels alone; a body deeper than that
//!     goes to `e_sub`. The number of binders fits the 6 bits it has in a key, and a shift by it is a shift.
//!  2. Every entry a node reads is a node before the loop begins, never a thunk: the mask of the node on top holds the
//!     variables of all nodes below it. An entry it does not read may be anything, and is masked away wherever eight
//!     entries are read at once. There is room to read below: p lies over the context (`DEPTH` words) but in the
//!     context's own loop, which reads single entries.
//!  3. A key of the memo is: the node (its lowest two bits are 0), in its lowest bit whether it is a wide key, the
//!     binders passed, the level substitution (26 bits: `Levels` gives out no more) if the node has a level parameter
//!     and 0 if not, and the entries of all its variables. It is compared word for word, the hash only finds the place.
//!     Which shape a key has (a window, up to eight entries side by side, wide) depends on node and binders alone, so
//!     two shapes never answer each other; the wide ones are marked besides, because their first words are a place.
//!  4. In the context the key is the node, the binders passed and the cell of the lowest variable read: a cell names
//!     all cells below it. `e_force` has put the cells the node reads into `cid` and `pool`.
//!  5. A wide key lies in a ring. Its slot's head holds a number given once in a run; the memo and a waiting frame keep
//!     both, and a slot is marked empty before it is written. A slot used again answers nobody (rule 11).
//!  6. The memo names nodes of the engine: `loop_forget` empties it where these are dropped (`Eng::forget`). The ring
//!     needs nothing: nobody but the memo asks it.
//!  7. A node of the table is the wanted one if both its parts and its tag are (rule 13). Two parts of the file: the
//!     file's table first, so the node has the id everybody else finds (rule 4); then the engine's.
//!  8. A new application has the record `facts` gives it (`app_facts`, the same instructions); the audit build compares
//!     them. Where a field is full earlier (`narrow`), Rust makes it.
//!  9. The stack has room: asked where the loop goes down (`end`), and behind that lies more than the longest spine
//!     needs. An odd entry of the stack is the end of a frame, a node never is.
//! 10. `Side` is one for all loops. `l_rare` has read it, and set `top` over everything that waits, before anything
//!     else runs; what a loop needs of it (levels, cells) is set again before it goes on.
//! 11. At depth 0 a lambda at the head of a spine is applied, read or not, open or closed, as in `e_go_redex` and
//!     `e_go_beta`; deeper it stays. (Not needed for the answer to be equal, but for its form.)
//! 13. A walk ends in time: a check that has missed `LEFT` times keeps every further key in `LOST`, which grows and
//!     loses nothing, so from there on a node is read once for each depth and each choice of what it reads. Its key is
//!     the whole question (node, binders, levels if there are any, every entry), it is emptied where the memo is and at
//!     the start of a check. Nodes with F_WIDE stay outside, as in condition 1.
//! 12. The instantiation looks at no budget and no flag, so nothing here is made while a limit was hit (condition 43).
use crate::clo::*;
use crate::engine::*;
use crate::engine_inst::LATE;
use crate::heap::*;
use crate::kernel::*;
use std::arch::x86_64::*;
use std::mem::offset_of;

const fn bits(b: u32, tiny: u32) -> u32 {
    if cfg!(tiny) {
        tiny
    } else {
        b
    }
}
/// Everything here lies in one piece from AT on (rule 10): the stack, the masks and `Side`, the memo, constants with
/// their levels put in, wide keys.
const AT: usize = 0x3200_0000_0000;
/// The loop asks for room where it goes down; from there one spine, and no more, goes on the stack before it asks
/// again, and a spine is shorter than 2^29.
const STACK_BYTES: usize = 1 << 30;
const STACK_ALL: usize = STACK_BYTES + (1 << 31) + (1 << 20);
const MASKS: usize = 8192;
const SIDE: usize = MASKS + 512;
const LMB: u32 = bits(if cfg!(oneplace) { 0 } else { 20 }, 4);
/// Misses of one check that go by without a table that grows; a check of `mathlib` has far fewer.
const LEFT: i64 = if cfg!(any(tiny, oneplace)) { 8 } else { 1 << 22 };
const LOST_MAX: usize = 1 << 24;
type Lost = std::collections::HashMap<Box<[u32]>, u32>;
static mut LOST_KEYS: Option<Lost> = None;
#[allow(static_mut_refs)]
fn lost() -> &'static mut Lost {
    unsafe { LOST_KEYS.get_or_insert_with(Lost::new) }
}
const LNB: u32 = bits(16, 3);
const WB: u32 = bits(16, 2);
const IMT: usize = AT + STACK_ALL + (1 << 14);
// 32 bytes of variables, 8 bytes of metadata and a 4-byte result.
// Slots only require u32 alignment. Use unaligned vector stores and
// align the next table independently, including the single-slot build.
const STRIDE: usize = 44;
const NCT: usize = IMT + (((STRIDE << LMB) + 63) & !63usize);
const _: () = assert!(STRIDE % 4 == 0 && NCT % 64 == 0 && WIDE % 32 == 0);
/// Keys of more than eight variables: a ring of slots, 32 bytes of head and eight windows. The head holds a number that
/// is never given twice; an entry of the memo, and a frame that will write one, name slot and number, so a slot used
/// again answers nobody (rule 11). The slot being filled has number 0.
const WIDE: usize = NCT + (16 << LNB);
const WSLOT: usize = 32 + 256;
const WIDE_END: usize = WIDE + (WSLOT << WB);
/// Below this `work` a node is made, not asked for.
const LOOP_WORK: u8 = 2;
#[repr(C, align(32))]
struct Side {
    mult: [u32; 8],
    keep: [u8; 16],
    work: [u8; 16],
    one: [u8; 16],
    // spreads a key over the memo; all 64 bits are needed: with a constant of 32 bits nodes with ids in a row share one
    // place, and a term with sharing is walked as a tree
    hash: u64,
    left: i64,  // misses this check may still have
    top: u64,   // the stack's top where no loop runs
    end: u64,   // over this nobody goes down
    eng: u64,   // &Kernel
    fmask: u64, // slots of the file's table - 1
    cm: u64,    // the memo of the context
    gp: u64,    // address of the cell of variable 0
    ls32: u64,  // level substitution << 32
    lsk: u64,   // level substitution << 38
    t: u64,
    d: u64,
    n: u64, // node, or key
    v: u64,
    wk: u64,  // free slot of the wide keys
    ser: u64, // the last number given
    // audit: `l_wrong`
    dice: u64,
    asking: u64,
    asked: u64,
}
const SD: *mut Side = (IMT - SIDE) as *mut Side;
const fn so(f: usize) -> i64 {
    f as i64 - SIDE as i64
}

// under the arguments of a spine: a node nobody makes (ids end at E0 + E_MAX), with a range over every depth
const SENT: u32 = id_of((1 << 30) - 1);
const T_SENT: u8 = 13;
const C_BETA: u32 = 1; // v: a lambda, its arguments on the stack
const C_REDEX: u32 = 2; // n: the lambda at the head, not read in the environment yet
const C_OTHER: u32 = 3; // n: a projection or a let
const C_FRAME: u32 = 4; // n: a frame of `l_rare`, or DOM where the body lies too deep; v: the answer
const C_LEAF: u32 = 5; // n: a constant or sort the small memo does not know; its value is an answer
const C_GROW: u32 = 6; // n: function and argument of an application that has no room, or that the loop does not make
const C_BIND: u32 = 7; // n: the two parts of a binder that is not there yet, v: its tag
const C_DEEP: u32 = 8;
const C_LOST: u32 = 9; // n: not in the memo, and this check has missed too often
const TOP: u32 = 1;
const _: () = assert!(NU == 4);
const MEMO: u32 = TOP + 4 * 1; // [key 32 bytes, node and depth, entry]
const CMEMO: u32 = TOP + 4 * 2; // [node and cell, entry]
const HEAD: u32 = TOP + 4 * 3;
const DOM: u32 = TOP + 4 * 4; // [n]
const BODY: u32 = TOP + 4 * 5; // [n, domain]
const LTY: u32 = TOP + 4 * 6; // [n]
const LVAL: u32 = TOP + 4 * 7; // [n, type]
const LBODY: u32 = TOP + 4 * 8; // [n, type, value]
const PRJ: u32 = TOP + 4 * 9; // [n]
const LOST: u32 = TOP + 4 * 10; // MEMO or CMEMO, written into the table that grows
const DMAX: u32 = MASK_BITS - 2; // a body at this depth + 1 is still read here

pub(crate) fn loop_setup(cm: *mut [u32; 4]) {
    map_fixed(AT, WIDE_END + 4096 - AT);
    unsafe {
        let m = (IMT - MASKS) as *mut u32;
        for i in 0..256 {
            for j in 0..8 {
                if i >> j & 1 != 0 {
                    *m.add(i * 8 + 7 - j) = u32::MAX
                }
            }
        }
        *SD = Side {
            mult: [0x2545F491, 0x5851F42D, 0x4C957F2D, 0x14057B7F, 0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F],
            hash: 0x9E37_79B9_7F4A_7C15,
            left: LEFT,
            keep: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, F_LP | F_WIDE | F_CELL, 0, 0],
            work: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255],
            one: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, APP, 0, 1, 0],
            top: AT as u64,
            end: (AT + STACK_BYTES) as u64,
            eng: 0,
            fmask: 0,
            cm: cm as u64,
            gp: 0,
            ls32: 0,
            lsk: 0,
            t: 0,
            d: 0,
            n: 0,
            v: 0,
            wk: WIDE as u64,
            ser: 0,
            dice: 1,
            asking: 0,
            asked: 0,
        };
        *rec(SENT) = Rec { range: u16::MAX, tag: T_SENT, ..Default::default() };
    }
}
/// The size of the file's table: told when the first question comes and whenever it changes.
pub(crate) fn loop_ftab(slots: usize) {
    unsafe { (*SD).fmask = slots as u64 - 1 }
}
/// No loop runs (a question begins).
#[inline(always)]
pub(crate) fn loop_begin() {
    unsafe {
        (*SD).top = AT as u64;
        if (*SD).left < 0 {
            lost().clear()
        }
        (*SD).left = LEFT;
    }
    #[cfg(any(audit, shadow))]
    unsafe {
        (*SD).asking = 0
    }
}
/// The engine's nodes are gone. The numbers of the wide keys go on.
pub(crate) fn loop_forget() {
    lost().clear();
    clear(IMT, NCT - IMT + (16 << LNB))
}
#[cfg(any(audit, shadow))]
pub(crate) fn asked() -> u64 {
    unsafe { (*SD).asked }
}
#[inline(always)]
unsafe fn top() -> *mut u32 {
    (*SD).top as *mut u32
}

extern "C" {
    // answer in the low half, code in the high half (0: done)
    fn lke_go_plain(k: *mut Kernel, n: u32, p: *const u32) -> u64;
    fn lke_go_levels(k: *mut Kernel, n: u32, p: *const u32) -> u64;
    fn lke_go_context(k: *mut Kernel, n: u32, p: *const u32) -> u64;
    // go on after a code: 0 with the node Side::n, 1 with the arguments of the function Side::v, 2 with the answer
    // Side::v
    fn lke_more_plain(k: *mut Kernel, state: u32, p: *const u32) -> u64;
    fn lke_more_levels(k: *mut Kernel, state: u32, p: *const u32) -> u64;
    fn lke_more_context(k: *mut Kernel, state: u32, p: *const u32) -> u64;
}

impl Kernel {
    /// Loose variables of n are the entries that end at p (variable 0), which may be thunks; level parameters are read
    /// through ls.
    #[inline(always)]
    pub(crate) fn l_inst<const TH: bool>(&mut self, n: u32, p: *const u32, ls: u32) -> u32 {
        let r = nd(n);
        if r.range == 0 && (ls == 0 || r.flags & F_LP == 0) {
            return n;
        }
        if r.tag == BVAR {
            if r.a as usize >= crate::clo::DEPTH {
                limit("too many open binders")
            }
            return if TH { self.e_slot(p, r.a) } else { unsafe { *p.sub(r.a as usize) } };
        }
        self.l_top::<TH>(n, r, p, ls)
    }
    #[inline(always)]
    fn l_top<const TH: bool>(&mut self, n: u32, r: &Rec, p: *const u32, ls: u32) -> u32 {
        if r.flags & F_WIDE != 0 {
            return self.e_sub(n, p, ls, 0);
        }
        if TH && r.range != 0 {
            // no entry of the window is late, or none of those that are read
            let built = r.mask < 256
                && unsafe {
                    let (v, late) = (_mm256_loadu_si256(p.sub(7) as *const __m256i), _mm256_set1_epi32(LATE as i32));
                    _mm256_testz_si256(v, late) != 0
                        || _mm256_testz_si256(
                            _mm256_and_si256(v, late),
                            _mm256_load_si256(((IMT - MASKS) as *const __m256i).add(r.mask as usize)),
                        ) != 0
                };
            if !built {
                self.e_slots(p, r.mask)
            }
        }
        let had = self.ex.neng;
        let y = unsafe {
            if ls != 0 && r.flags & F_LP != 0 {
                (*SD).ls32 = (ls as u64) << 32;
                (*SD).lsk = (ls as u64) << 38;
                let y = lke_go_levels(self, n, p);
                if y >> 32 == 0 {
                    y as u32
                } else {
                    self.l_rare::<1>(y, p, ls)
                }
            } else {
                let y = lke_go_plain(self, n, p);
                if y >> 32 == 0 {
                    y as u32
                } else {
                    self.l_rare::<0>(y, p, 0)
                }
            }
        };
        self.l_judge(n, p, ls, y, had);
        y
    }
    /// The same in the context itself: p is one of the first cells of the pool, everything is built, there is no level
    /// to put in.
    #[inline(always)]
    pub(crate) fn l_ctx(&mut self, n: u32, p: *const u32) -> u32 {
        let r = nd(n);
        if r.range == 0 {
            return n;
        }
        if r.flags & F_WIDE != 0 {
            return self.e_sub_ctx(n, p, 0);
        }
        if r.tag == BVAR {
            return unsafe { *p.sub(r.a as usize) };
        }
        let had = self.ex.neng;
        let y = unsafe {
            (*SD).gp = self.en.cid.as_ptr() as u64 + (p as u64 - self.en.pool.as_ptr() as u64);
            let y = lke_go_context(self, n, p);
            if y >> 32 == 0 {
                y as u32
            } else {
                self.l_rare::<2>(y, p, 0)
            }
        };
        self.l_judge(n, p, 0, y, had);
        y
    }
    /// Audit and shadow build: the recursion says the same, and the records of the applications made meanwhile (nodes
    /// from `had` on) are what `facts` says.
    #[cfg(any(audit, shadow))]
    #[inline(never)]
    fn l_judge(&mut self, n: u32, p: *const u32, ls: u32, y: u32, had: u32) {
        #[cfg(audit)]
        if self.audit_skip() {
            return;
        }
        for id in ids(had, self.ex.neng) {
            if !app_is_right(id) {
                limit("AUDIT: the loop made a wrong application")
            }
        }
        self.e_hit("the loop of instantiation", y, |k| k.e_sub(n, p, ls, 0));
        self.l_wrong(n, p, ls);
    }
    /// A wrong question after each right one (rule 7): the same node once more, one of the entries it reads replaced by
    /// a sort. A key that forgets a variable gives the answer of before.
    #[cfg(any(audit, shadow))]
    fn l_wrong(&mut self, n: u32, p: *const u32, ls: u32) {
        let r = nd(n);
        let s = unsafe { &mut *SD };
        s.dice = s.dice.wrapping_mul(0x5851F42D4C957F2D).wrapping_add(0x14057B7EF767814F);
        let vars = r.mask.count_ones();
        // each time where the key is no single window, else now and then
        if s.asking != 0 || vars == 0 || r.mask >> r.mask.trailing_zeros() < 256 && s.dice >> 62 != 0 {
            return;
        }
        s.asking = 1;
        let mut m = r.mask;
        for _ in 0..(s.dice >> 32) as u32 % vars {
            m &= m - 1
        }
        let (p0, v) = (self.en.ptop, m.trailing_zeros());
        self.e_deep();
        for i in (0..r.extent()).rev() {
            let x = if i == v {
                self.mk_sort(0)
            } else if r.mask >> i & 1 != 0 {
                unsafe { *p.sub(i as usize) }
            } else {
                0
            };
            self.e_push_pool(x);
        }
        let q = unsafe { self.en.pool.as_ptr().add(self.en.ptop as usize - 1) };
        let y = self.l_inst::<false>(n, q, ls);
        let x = self.e_sub(n, q, ls, 0);
        if x != y && !self.same_term(x, y) {
            limit(&format!(
                "AUDIT: the loop of instantiation, one entry changed:\n  {}\n  {}",
                self.show(y, 6),
                self.show(x, 6)
            ))
        }
        self.en.ptop = p0;
        unsafe {
            (*SD).asking = 0;
            (*SD).asked += 1
        }
    }
    #[cfg(not(any(audit, shadow)))]
    #[inline(always)]
    fn l_judge(&mut self, _n: u32, _p: *const u32, _ls: u32, _y: u32, _had: u32) {}

    /// What the loop hands back is done here, then the loop goes on where it was. Every recursion of the loops goes
    /// through here.
    #[inline(never)]
    unsafe fn l_rare<const K: u8>(&mut self, mut r: u64, p: *const u32, ls: u32) -> u32 {
        self.e_deep();
        loop {
            let s = &mut *SD;
            let (n, mut v, mut t, mut d) = (s.n as u32, s.v as u32, s.t as *mut u32, s.d as u32);
            let hi = (s.n >> 32) as u32;
            let mut next = 0; // a node to be read
            let mut state = 2;
            s.top = t as u64;
            macro_rules! push {
                ($a:expr) => {{
                    *t = $a;
                    t = t.add(1);
                }};
            }
            macro_rules! pop {
                () => {{
                    t = t.sub(1);
                    *t
                }};
            }
            match (r >> 32) as u32 {
                C_BETA => (v, t) = self.l_beta::<K>(v, t, p, ls),
                C_REDEX => (v, t) = self.l_redex::<K>(n, t, p, ls),
                C_GROW => {
                    v = self.mk_app(n, hi);
                    state = 1
                }
                C_LOST => {
                    if let Some(y) = self.with_key(n, d, p, ls, |key| lost().get(key).copied()) {
                        t = t.sub(if K == 2 { 5 } else { 13 });
                        v = y
                    } else {
                        next = n;
                        state = 3
                    }
                }
                C_BIND => v = self.ex.mk(v as u8, n, hi, 0, false),
                C_LEAF => v = self.l_leaf(n, ls),
                C_OTHER => {
                    let r = nd(n);
                    push!(n);
                    if r.tag == PROJ {
                        push!(PRJ);
                        next = r.c
                    } else {
                        push!(LTY);
                        next = r.a
                    }
                }
                C_FRAME => match n {
                    LOST => {
                        // the node is the first word of the key in both frames; the memo gets the entry as well
                        let m = *t.sub(4) & !(NU - 1);
                        if lost().len() >= LOST_MAX {
                            limit("one check makes too many terms")
                        }
                        self.with_key(m, d, p, ls, |key| lost().insert(key.into(), v));
                        let e = t.sub(2).cast::<u64>().read_unaligned();
                        if K == 2 {
                            *(e as *mut [u32; 4]) = [*t.sub(4), *t.sub(3), d, v];
                            t = t.sub(4)
                        } else {
                            std::ptr::copy_nonoverlapping(t.sub(12), e as *mut u32, 10);
                            *(e as *mut u32).add(10) = v;
                            t = t.sub(12)
                        }
                    }
                    PRJ => {
                        let r = nd(pop!());
                        v = self.e_proj(r.a, r.b, v)
                    }
                    // the body stands too deep for the mask: the recursion reads it
                    DOM => {
                        let r = nd(pop!());
                        s.top = t as u64;
                        let b = self.e_sub(r.b, p, ls, d + 1);
                        v = self.ex.mk(r.tag, v, b, 0, false)
                    }
                    LTY => {
                        let r = nd(*t.sub(1));
                        push!(v);
                        push!(LVAL);
                        next = r.b
                    }
                    LVAL => {
                        if d > DMAX {
                            let a = pop!();
                            let r = nd(pop!());
                            s.top = t as u64;
                            let b = self.e_sub(r.c, p, ls, d + 1);
                            v = self.mk_let(a, v, b)
                        } else {
                            let r = nd(*t.sub(2));
                            push!(v);
                            push!(LBODY);
                            d += 1;
                            next = r.c
                        }
                    }
                    LBODY => {
                        d -= 1;
                        let b = pop!();
                        let a = pop!();
                        t = t.sub(1);
                        v = self.mk_let(a, b, v)
                    }
                    _ => limit("a frame nobody knows"),
                },
                _ => limit("too deep"),
            }
            if next != 0 && state != 3 {
                let r = nd(next);
                if r.bound_by(d) && (ls == 0 || r.flags & F_LP == 0) {
                    v = next
                } else if r.tag == BVAR {
                    v = *p.sub((r.a - d) as usize)
                } else {
                    state = 0
                }
            }
            let s = &mut *SD;
            s.n = next as u64;
            s.v = v as u64;
            s.t = t as u64;
            s.d = d as u64;
            r = match K {
                0 => lke_more_plain(self, state, p),
                1 => {
                    s.ls32 = (ls as u64) << 32;
                    s.lsk = (ls as u64) << 38;
                    lke_more_levels(self, state, p)
                }
                _ => {
                    s.gp = self.en.cid.as_ptr() as u64 + (p as u64 - self.en.pool.as_ptr() as u64);
                    lke_more_context(self, state, p)
                }
            };
            if r >> 32 == 0 {
                return r as u32;
            }
        }
    }
    /// The complete key fits on the stack. Its header is followed by at most
    /// one word per set bit of the 64-bit mask. Only an insertion needs ownership.
    #[inline(never)]
    unsafe fn with_key<T>(&self, n: u32, d: u32, p: *const u32, ls: u32, use_key: impl FnOnce(&[u32]) -> T) -> T {
        let r = nd(n);
        let mut key = [0u32; 3 + u64::BITS as usize];
        key[0] = n;
        key[1] = d;
        key[2] = if r.flags & F_LP != 0 { ls } else { 0 };
        let mut len = 3;
        let mut m = r.mask >> d;
        while m != 0 {
            key[len] = *p.sub(m.trailing_zeros() as usize);
            len += 1;
            m &= m - 1;
        }
        use_key(&key[..len])
    }
    /// A constant or sort with its levels put in; the small memo keeps it.
    #[inline(never)]
    unsafe fn l_leaf(&mut self, n: u32, ls: u32) -> u32 {
        let r = nd(n);
        let y = match r.tag {
            CONST => {
                let l = self.lv.sub_list(r.b, ls);
                self.mk_const(r.a, l)
            }
            SORT => {
                let l = self.lv.sub_level(r.a, ls);
                self.mk_sort(l)
            }
            _ => limit("a level parameter where none can be"),
        };
        *(NCT as *mut [u64; 2]).add(_mm_crc32_u32(ls, n) as usize & ((1 << LNB) - 1)) =
            [n as u64 | (ls as u64) << 32, y as u64];
        y
    }
    /// The arguments on the stack, the first one on top, down to SENT, read into the pool; how many, and the stack
    /// without them.
    #[inline(always)]
    unsafe fn l_args<const K: u8>(&mut self, mut t: *mut u32, p: *const u32, ls: u32) -> (u32, *mut u32) {
        let mut k = 0;
        loop {
            t = t.sub(1);
            let b = *t;
            if b == SENT {
                break;
            }
            (*SD).top = t as u64;
            // in the context its own loop: it has the better key, and under the pool nothing may be read (condition 2)
            let x = if K == 2 { self.l_ctx(b, p) } else { self.l_inst::<false>(b, p, ls) };
            self.e_push_pool(x);
            k += 1;
        }
        (*SD).top = t as u64;
        (k, t)
    }
    /// The lambda v applied to the arguments on the stack.
    #[inline(never)]
    unsafe fn l_beta<const K: u8>(&mut self, v: u32, t: *mut u32, p: *const u32, ls: u32) -> (u32, *mut u32) {
        self.e_deep();
        let p0 = self.en.ptop;
        let (k, t) = self.l_args::<K>(t, p, ls);
        let y = self.e_beta(v, p0, k);
        self.en.ptop = p0;
        (y, t)
    }
    /// The lambda n, not read yet, applied to the arguments on the stack: its body is read with them behind the
    /// environment, no lambda is built (`e_go_redex`).
    #[inline(never)]
    unsafe fn l_redex<const K: u8>(&mut self, n: u32, t: *mut u32, p: *const u32, ls: u32) -> (u32, *mut u32) {
        self.e_deep();
        let p0 = self.en.ptop;
        let have = nd(n).extent();
        for i in (0..have).rev() {
            self.e_push_pool(*p.sub(i as usize))
        }
        let (k, t) = self.l_args::<K>(t, p, ls);
        let (mut b, mut j) = (nd(n).b, 1);
        while j < k && nd(b).tag == LAM {
            b = nd(b).b;
            j += 1
        }
        let v = self.e_inst_c(b, p0, have + j, ls);
        let y = if j < k { self.e_beta(v, p0 + have + j, k - j) } else { v };
        self.en.ptop = p0;
        (y, t)
    }
}

std::arch::global_asm!(r"
.macro LKE_ISETUP
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r9, rdx
    movabs r8, {nodes}
    movabs r14, {imt}
    mov [r14 + {s_eng}], rdi
    mov r11, [rdi + {etab}]
    dec r11
    movabs rdi, {etab_at}
    movabs rdx, {engine_bits}
    movabs r12, {ftab_at}
.endm
.macro LKE_IDONE
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    vzeroupper
    ret
.endm
# to Rust with a code; n is rbx, v is rbp
.macro LKE_IOUT code
    mov [r14 + {s_n}], rbx
    mov [r14 + {s_v}], rbp
    mov [r14 + {s_t}], r10
    mov [r14 + {s_d}], r13
    movabs rax, \code << 32
    LKE_IDONE
.endm
# Depth never exceeds DMAX + 1. In the levels loop F_LP
# therefore sorts above every depth. BVAR never carries F_LP,
# so ecx also holds its exact range after a failed comparison.
.macro LKE_RANGE node ls
.if \ls
    mov ecx, [r8 + \node*8 + {o_range}]
    and ecx, 65535 | ({f_lp} << 24)
.else
    movzx ecx, word ptr [r8 + \node*8 + {o_range}]
.endif
.endm
.macro LKE_ISTAYS ls to
    cmp ecx, r13d
    jbe \to
.endm
# the value of the constant or sort rbx under the level substitution into eax, or to the label
.macro LKE_ILEAF miss
    mov eax, [r14 + {s_ls32} + 4]
    crc32 eax, ebx
    and eax, {lnmask}
    shl eax, 4
    mov rcx, [r14 + {s_ls32}]
    or rcx, rbx
    cmp [r14 + rax + {nct}], rcx
    jne \miss
    mov eax, [r14 + rax + {nct} + 8]
.endm
.macro LKE_IGO go more ls ctx
    .globl \go
    .globl \more
    .p2align 6
\go:
    LKE_ISETUP
    mov ebx, esi
    mov r10, [r14 + {s_top}]
    mov dword ptr [r10], {k_top}
    add r10, 4
    xor r13d, r13d
.if \ctx
    mov r15, [r14 + {s_gp}]
.else
    xor r15d, r15d
.endif
    jmp .Le1\@
    .p2align 4
\more:
    LKE_ISETUP
    mov r10, [r14 + {s_t}]
    mov r13, [r14 + {s_d}]
.if \ctx
    mov r15, [r14 + {s_gp}]
.else
    mov r15, r13
    shl r15, 32
.endif
    mov rbx, [r14 + {s_n}]
    mov rbp, [r14 + {s_v}]
    cmp esi, 1
    je .Largs\@
    ja .Lback\@
    # ---- a node that changes: rbx
.Le1\@:
.if \ctx
    # the cell of the lowest variable names all of them, at any depth
    shrx rax, [r8 + rbx*8], r13
    tzcnt rcx, rax
    neg rcx
    mov eax, [r15 + rcx * 4]
    shl rax, 32
    or rax, rbx
    mov ecx, r13d
    crc32 rcx, rax
    and ecx, {cmask}
    shl ecx, 4
    add rcx, [r14 + {s_cm}]
    cmp [rcx], rax
    jne .Lcmiss\@
    cmp [rcx + 8], r13d
    jne .Lcmiss\@
    mov ebp, [rcx + 12]
    jmp .Lret\@
.Lcmiss\@:
    mov [r10], rax
    mov [r10 + 8], rcx
    mov dword ptr [r10 + 16], {k_cmemo}
    add r10, 20
    dec qword ptr [r14 + {s_left}]
    js .Llost\@
.else
    cmp byte ptr [r8 + rbx*8 + {o_work}], {loop_work}
    jb .Lbuild\@
    shrx rax, [r8 + rbx*8], r13
    tzcnt rcx, rax
    shrx rax, rax, rcx
    cmp rax, 255
    ja .Lfar\@
    # the window of eight entries from the lowest variable on, those that are not read masked away
    shl eax, 5
    neg rcx
    vmovdqu ymm0, [r9 + rcx * 4 - 28]
    vpand ymm0, ymm0, [r14 + rax - {masks}]
.Lmix\@:
    vpmulld ymm1, ymm0, [r14 + {s_mult}]
    vextracti128 xmm2, ymm1, 1
    vpaddd xmm1, xmm1, xmm2
    vmovq rax, xmm1
    vpextrq rcx, xmm1, 1
    xor rax, rcx
    lea rbp, [rbx + r15]
.if \ls
    test byte ptr [r8 + rbx*8 + {o_flags}], {f_lp}
    jz 7f
    add rbp, [r14 + {s_lsk}]
7:
.endif
    xor rax, rbp
    imul rax, [r14 + {s_hash}]
    .if {imshift} == 64
    xor eax, eax
    .else
    shr rax, {imshift}
    imul eax, eax, {stride}
    .endif
    add rax, r14
    cmp [rax + 32], rbp
    jne .Lmiss\@
    vpxor ymm1, ymm0, [rax]
    vptest ymm1, ymm1
    jnz .Lmiss\@
    mov ebp, [rax + 40]
    jmp .Lret\@
.Lmiss\@:
    vmovdqu [r10], ymm0
    mov [r10 + 32], rbp
    mov [r10 + 40], rax
    mov dword ptr [r10 + 48], {k_memo}
    add r10, 52
    dec qword ptr [r14 + {s_left}]
    js .Llost\@
.endif
.Lbuild\@:
    cmp r10, [r14 + {s_end}]
    ja .Ldeep\@
    cmp byte ptr [r8 + rbx*8 + {o_tag}], {app}
    jne .Lother\@
    # down the spine to a part that stays
    mov dword ptr [r10], {sent}
.Ldown\@:
    mov eax, [r8 + rbx*8 + 12]
    add r10, 4
    mov [r10], eax
    mov ebx, [r8 + rbx*8 + 8]
    LKE_RANGE rbx, \ls
    cmp byte ptr [r8 + rbx*8 + {o_tag}], {app}
    jne .Lhead\@
    cmp ecx, r13d
    ja .Ldown\@
    # a prefix that stays; at depth 0 with a lambda at its head: down to the lambda
    add r10, 4
    mov ebp, ebx
    test r13d, r13d
    jne .Largs\@
    mov eax, [r8 + rbx*8 + {o_head}]
    cmp byte ptr [r8 + rax*8 + {o_tag}], {lam}
    jne .Largs\@
8:  mov eax, [r8 + rbx*8 + 12]
    mov [r10], eax
    add r10, 4
    mov ebx, [r8 + rbx*8 + 8]
    cmp byte ptr [r8 + rbx*8 + {o_tag}], {app}
    je 8b
.Lredex\@:
    LKE_IOUT {c_redex}
.Lhead\@:
    add r10, 4
    mov ebp, ebx
    LKE_ISTAYS \ls .Lheadstays\@
    cmp byte ptr [r8 + rbx*8 + {o_tag}], {bvar}
    jne .Lheadopen\@
    sub ecx, r13d
    neg rcx
    mov ebp, [r9 + rcx * 4 + 4]
    test r13d, r13d
    jne .Largs\@
    cmp byte ptr [r8 + rbp*8 + {o_tag}], {lam}
    jne .Largs\@
    LKE_IOUT {c_beta}
.Lheadstays\@:
    # at depth 0 a lambda at the head is applied, whether it stays or not
    cmp byte ptr [r8 + rbx*8 + {o_tag}], {lam}
    jne .Largs\@
    test r13d, r13d
    je .Lredex\@
    jmp .Largs\@
.Lheadopen\@:
    cmp byte ptr [r8 + rbx*8 + {o_tag}], {lam}
    jne 5f
    test r13d, r13d
    je .Lredex\@
5:
.if \ls
    cmp byte ptr [r8 + rbx*8 + {o_tag}], {const_}
    ja 6f
    LKE_ILEAF .Lheadleaf\@
    mov ebp, eax
    jmp .Largs\@
6:
.endif
    mov dword ptr [r10], {k_head}
    add r10, 4
    jmp .Le1\@
    # ---- the arguments, last pushed first: rbp applied to them
    .p2align 4
.Largs\@:
    # Read directly into the join register. Only the recursive path needs rbx.
    mov eax, [r10 - 4]
    sub r10, 4
    LKE_RANGE rax, \ls
    LKE_ISTAYS \ls .Ljoin\@
    cmp byte ptr [r8 + rax*8 + {o_tag}], {bvar}
    jne .Lnotvar\@
    sub ecx, r13d
    neg rcx
    mov eax, [r9 + rcx * 4 + 4]
.Ljoin\@:
    shl rax, 32
    or rax, rbp
    mov ecx, {app}
    crc32 rcx, rax
    test rax, rdx
    je .Lfile\@
.Lengine\@:
    and ecx, r11d
    mov ebp, [rdi + rcx * 4]
    cmp [r8 + rbp*8 + 8], rax
    jne .Lcoll\@
    cmp byte ptr [r8 + rbp*8 + {o_tag}], {app}
    je .Largs\@
.Lcoll\@:
    test ebp, ebp
    je .Lnew\@
    inc ecx
    jmp .Lengine\@
    # both parts are nodes of the file: so may be the whole
.Lfile\@:
    # Keep the original hash in ecx for an engine lookup after a file miss.
    # Advance the file probe only after a collision.
    mov esi, ecx
4:  and esi, [r14 + {s_fmask}]
    mov ebp, [r12 + rsi * 4]
    test ebp, ebp
    je .Lengine\@
    cmp [r8 + rbp*8 + 8], rax
    jne 5f
    cmp byte ptr [r8 + rbp*8 + {o_tag}], {app}
    je .Largs\@
5:  inc esi
    jmp 4b
.Lnotvar\@:
    cmp eax, {sent}
    je .Lret\@
    mov ebx, eax
.if \ls
    cmp byte ptr [r8 + rbx*8 + {o_tag}], {const_}
    ja 6f
    LKE_ILEAF .Largleaf\@
    jmp .Ljoin\@
6:
.endif
    mov [r10], ebp
    add r10, 4
    jmp .Le1\@
    # ---- a new application: key rax, free slot rcx (`app_new`, `app_facts`)
.Lnew\@:
.if {makes}
    mov rsi, [r14 + {s_eng}]
    mov ebp, [rsi + {neng}]
    cmp ebp, [rsi + {efull}]
    jae .Lgrow\@
    add dword ptr [rsi + {neng}], {nu}
    mov [rdi + rcx * 4], ebp
    mov ecx, eax
    mov rsi, rax
    shr rsi, 32
    vmovdqa xmm1, [r8 + rcx*8 + 16]
    vmovdqa xmm2, [r8 + rsi*8 + 16]
    vpmaxuw xmm3, xmm1, xmm2
    vpor xmm4, xmm1, xmm2
    vpand xmm2, xmm2, [r14 + {s_work}]
    vpor xmm2, xmm2, [r14 + {s_one}]
    vpaddusb xmm2, xmm1, xmm2
    vpand xmm4, xmm4, [r14 + {s_keep}]
    vpor xmm4, xmm4, [r14 + {s_one}]
    vpblendw xmm2, xmm2, xmm1, 0x0C
    vpblendw xmm4, xmm4, xmm2, 0x8C
    vpblendw xmm4, xmm4, xmm3, 0x30
    mov rbx, [r8 + rcx*8]
    or rbx, [r8 + rsi*8]
    mov [r8 + rbp*8], rbx
    mov [r8 + rbp*8 + 8], rax
    vmovdqa [r8 + rbp*8 + 16], xmm4
    jmp .Largs\@
.endif
.Lgrow\@:
    mov rbx, rax
    LKE_IOUT {c_grow}
    # ---- an answer: rbp. A function that waits takes it as its argument
    .p2align 4
.Lret\@:
    mov eax, [r10 - 4]
    sub r10, 4
    test al, 1
    jne .Lframe\@
    xchg eax, ebp
    jmp .Ljoin\@
.Lframe\@:
.if \ctx
    cmp eax, {k_cmemo}
    jne 1f
    mov rcx, [r10 - 8]
    mov rax, [r10 - 16]
    mov [rcx], rax
    mov [rcx + 8], r13d
    mov [rcx + 12], ebp
    sub r10, 16
    jmp .Lret\@
.else
    cmp eax, {k_memo}
    jne 1f
    vmovdqu ymm0, [r10 - 48]
    mov rax, [r10 - 8]
    mov rcx, [r10 - 16]
    vmovdqu [rax], ymm0
    mov [rax + 32], rcx
    mov [rax + 40], ebp
    sub r10, 48
    jmp .Lret\@
.endif
1:  cmp eax, {k_top}
    jne 2f
    mov [r14 + {s_top}], r10
    mov eax, ebp
    LKE_IDONE
2:  cmp eax, {k_head}
    je .Largs\@
    cmp eax, {k_dom}
    jne 3f
    # the domain is made: the body stands under one binder more
    cmp r13d, {dmax}
    ja 4f
    mov ebx, [r10 - 4]
    mov [r10], ebp
    mov dword ptr [r10 + 4], {k_body}
    add r10, 8
    inc r13d
.if \ctx
.else
    mov r15, r13
    shl r15, 32
.endif
    mov ebx, [r8 + rbx*8 + 12]
    jmp .Lsub\@
3:  cmp eax, {k_body}
    jne 4f
    # both parts are made: is the binder there?
    dec r13d
.if \ctx
.else
    mov r15, r13
    shl r15, 32
.endif
    mov ebx, [r10 - 8]
    mov eax, ebp
    shl rax, 32
    mov ecx, [r10 - 4]
    or rax, rcx
    sub r10, 8
    movzx ebx, byte ptr [r8 + rbx*8 + {o_tag}]
    test rax, rdx
    je 6f
    mov ecx, ebx
    crc32 rcx, rax
5:  and ecx, r11d
    mov ebp, [rdi + rcx * 4]
    test ebp, ebp
    je 6f
    inc ecx
    cmp [r8 + rbp*8 + 8], rax
    jne 5b
    cmp [r8 + rbp*8 + {o_tag}], bl
    jne 5b
    jmp .Lret\@
6:  mov ebp, ebx
    mov rbx, rax
    LKE_IOUT {c_bind}
4:  mov ebx, eax
    LKE_IOUT {c_frame}
    # ---- no application: a binder's domain is a question of its own
.Lother\@:
    movzx eax, byte ptr [r8 + rbx*8 + {o_tag}]
.if \ls
    cmp eax, {const_}
    ja 6f
    LKE_ILEAF .Lleafout\@
    mov ebp, eax
    jmp .Lret\@
6:
.endif
    cmp eax, {pi}
    ja .Lrust\@
    mov [r10], ebx
    mov dword ptr [r10 + 4], {k_dom}
    add r10, 8
    mov ebx, [r8 + rbx*8 + 8]
    # the value of rbx, whatever it is, as an answer
.Lsub\@:
    LKE_RANGE rbx, \ls
    mov ebp, ebx
    LKE_ISTAYS \ls .Lret\@
    cmp byte ptr [r8 + rbx*8 + {o_tag}], {bvar}
    jne .Le1\@
    sub ecx, r13d
    neg rcx
    mov ebp, [r9 + rcx * 4 + 4]
    jmp .Lret\@
.if \ctx
.else
    # ---- the variables read lie further apart than a window: eight at most side by side
.Lfar\@:
    shrx rax, [r8 + rbx*8], r13
    popcnt rbp, rax
    cmp ebp, 8
    ja .Lwide\@
    vpxor xmm0, xmm0, xmm0
    vmovdqu [r10], ymm0
4:  tzcnt rcx, rax
    neg rcx
    mov ecx, [r9 + rcx * 4]
    mov [r10], ecx
    add r10, 4
    blsr rax, rax
    jne 4b
    neg rbp
    lea r10, [r10 + rbp * 4]
    vmovdqu ymm0, [r10]
    jmp .Lmix\@
    # more: masked windows from the lowest variable on, in the free slot
.Lwide\@:
    tzcnt rcx, rax
    shrx rax, rax, rcx
    neg rcx
    lea rbp, [r9 + rcx * 4 - 28]
    mov rsi, [r14 + {s_wk}]
    vpxor xmm1, xmm1, xmm1
4:  movzx ecx, al
    shl ecx, 5
    vmovdqu ymm0, [rbp]
    vpand ymm0, ymm0, [r14 + rcx - {masks}]
    add rsi, 32
    vmovdqa [rsi], ymm0
    vpaddd ymm1, ymm1, ymm0
    vpmulld ymm1, ymm1, [r14 + {s_mult}]
    sub rbp, 32
    shr rax, 8
    jne 4b
    vextracti128 xmm2, ymm1, 1
    vpaddd xmm1, xmm1, xmm2
    vmovq rax, xmm1
    vpextrq rcx, xmm1, 1
    xor rax, rcx
    lea rbp, [rbx + r15 + 1]
.if \ls
    test byte ptr [r8 + rbx*8 + {o_flags}], {f_lp}
    jz 7f
    add rbp, [r14 + {s_lsk}]
7:
.endif
    xor rax, rbp
    imul rax, [r14 + {s_hash}]
    .if {imshift} == 64
    xor eax, eax
    .else
    shr rax, {imshift}
    imul eax, eax, {stride}
    .endif
    add rax, r14
    cmp [rax + 32], rbp
    jne 6f
    # its key: the slot still has the number, and window for window the same
    push rdi
    mov rcx, [rax]
    mov rdi, [rax + 8]
    cmp [rcx], rdi
    jne 5f
    sub rcx, [r14 + {s_wk}]
4:  vmovdqa ymm0, [rsi]
    vpxor ymm0, ymm0, [rsi + rcx]
    vptest ymm0, ymm0
    jnz 5f
    sub rsi, 32
    cmp rsi, [r14 + {s_wk}]
    jne 4b
    pop rdi
    mov ebp, [rax + 40]
    jmp .Lret\@
5:  pop rdi
    # new: the slot gets the next number and the ring goes on
6:  mov rcx, [r14 + {s_wk}]
    mov rsi, [r14 + {s_ser}]
    inc rsi
    mov [r14 + {s_ser}], rsi
    mov [rcx], rsi
    vmovdqa xmm0, [rcx]
    vpslldq xmm0, xmm0, 8
    vpinsrq xmm0, xmm0, rcx, 0
    add rcx, {wslot}
    lea rsi, [r14 + {wend}]
    cmp rcx, rsi
    jb 4f
    lea rcx, [r14 + {wide}]
4:  mov qword ptr [rcx], 0
    mov [r14 + {s_wk}], rcx
    jmp .Lmiss\@
.endif
    # ---- ways out
.Lback\@:
    cmp esi, 3
    jne .Lret\@
    jmp .Lbuild\@
.Llost\@:
    mov dword ptr [r10 - 4], {k_lost}
    LKE_IOUT {c_lost}
.if \ls
.Lheadleaf\@:
    mov dword ptr [r10], {k_head}
    add r10, 4
.Lleafout\@:
    LKE_IOUT {c_leaf}
.Largleaf\@:
    mov [r10], ebp
    add r10, 4
    LKE_IOUT {c_leaf}
.endif
.Lrust\@:
    LKE_IOUT {c_other}
.Ldeep\@:
    LKE_IOUT {c_deep}
.endm
LKE_IGO lke_go_plain lke_more_plain 0 0
LKE_IGO lke_go_levels lke_more_levels 1 0
LKE_IGO lke_go_context lke_more_context 0 1
",
    nodes = const BASE, imt = const IMT, etab_at = const ETAB_AT, engine_bits = const (E0 as u64 | (E0 as u64) << 32), ftab_at = const FTAB_AT, nu = const NU, masks = const MASKS, nct = const (NCT - IMT),
    wide = const (WIDE - IMT), wend = const (WIDE_END - IMT), wslot = const WSLOT, stride = const STRIDE, imshift = const (64 - LMB as i32), lnmask = const (1u32 << LNB) - 1, cmask = const (1u32 << CMB) - 1,
    etab = const offset_of!(Kernel, ex.etab), neng = const offset_of!(Kernel, ex.neng), efull = const offset_of!(Kernel, ex.efull), makes = const !cfg!(narrow) as u32,
    o_range = const offset_of!(Rec, range), o_tag = const offset_of!(Rec, tag), o_flags = const offset_of!(Rec, flags), o_work = const offset_of!(Rec, work), o_head = const offset_of!(Rec, head),
    s_mult = const so(offset_of!(Side, mult)), s_hash = const so(offset_of!(Side, hash)), s_left = const so(offset_of!(Side, left)), s_keep = const so(offset_of!(Side, keep)), s_work = const so(offset_of!(Side, work)), s_one = const so(offset_of!(Side, one)), s_top = const so(offset_of!(Side, top)),
    s_end = const so(offset_of!(Side, end)), s_eng = const so(offset_of!(Side, eng)), s_fmask = const so(offset_of!(Side, fmask)), s_cm = const so(offset_of!(Side, cm)),
    s_gp = const so(offset_of!(Side, gp)), s_ls32 = const so(offset_of!(Side, ls32)), s_lsk = const so(offset_of!(Side, lsk)), s_t = const so(offset_of!(Side, t)), s_d = const so(offset_of!(Side, d)),
    s_n = const so(offset_of!(Side, n)), s_v = const so(offset_of!(Side, v)), s_wk = const so(offset_of!(Side, wk)), s_ser = const so(offset_of!(Side, ser)),
    f_lp = const F_LP, app = const APP, lam = const LAM, pi = const PI, bvar = const BVAR, const_ = const CONST, sent = const SENT as i32, loop_work = const LOOP_WORK, dmax = const DMAX,
    k_top = const TOP as i32, k_memo = const MEMO as i32, k_cmemo = const CMEMO as i32, k_head = const HEAD as i32, k_dom = const DOM as i32, k_body = const BODY as i32,
    c_beta = const C_BETA, c_redex = const C_REDEX, c_other = const C_OTHER, c_frame = const C_FRAME, c_leaf = const C_LEAF, c_grow = const C_GROW, c_bind = const C_BIND, c_deep = const C_DEEP, c_lost = const C_LOST, k_lost = const LOST as i32,
);
const _: () = assert!(
    offset_of!(Rec, tag) == offset_of!(Rec, range) + 2
        && offset_of!(Rec, flags) == offset_of!(Rec, range) + 3
        && offset_of!(Rec, a) == 8
        && offset_of!(Rec, b) == 12
        && offset_of!(Rec, head) == 20
);
const _: () = assert!(CONST == 3 && SORT == 2 && BVAR == 1 && LAM == 5 && PI == 6);
