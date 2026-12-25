//! Engine: instantiation as one loop. It answers what `e_sub` answers in `engine_inst.rs`, node for node, for nodes
//! without F_WIDE; those with it, and bodies too deep for the mask, stay with `e_sub`. The loop is written by hand
//! because its price is the price of an open check. It comes in three kinds (`V_KIND`): plain, with levels to put in,
//! and in the context itself.
//!
//! It recurses by `call` and `ret` on the machine's stack. What to do with a node is one jump through a table (`DISP`)
//! by the word that holds its tag and flags, by the kind of loop and by the state it is in: 0 and 1 the next argument of
//! a spine, 2 the function part on the way down, 3 a value wanted, 4 a node to be made. A spine lies on the stack: 0,
//! then its arguments, the last one deepest. The 0 is node 0, whose tag nobody else has: it leads to `ret`, and a spine
//! ends so. Rust is called where something is rare (`V_RUST`): a table that is full, beta, projections, lets, levels put
//! in for the first time, what lies too deep.
//!
//! Registers: r8 nodes (the record of rbx is at r8 + 8 * rbx), r9 address of variable 0, r10 the next free id, r11 slots
//! of the table of applications - 1, rdi that table, rdx the factor of the hash, r13 binders passed, r14 the memo, r15 the
//! binders and the levels of a key (in the context: address of variable 0's cell), r12 levels << 32 (in the context: its
//! memo), ymm6 and ymm7 what a new application takes from its parts, rbx the node, rax the function so far or the
//! answer; rcx, rsi, rbp, ymm0 to ymm5 free. An answer in rax has its upper half zero.
//!
//! What makes the answer right:
//!  1. The loop reads no node with F_WIDE. So in what it reads a mask is exact and every variable is under 63: a
//!     changed node lies under at most DMAX + 1 binders, or it changes for its levels alone; a body deeper than that
//!     goes to `e_sub`. The number of binders fits the 6 bits it has in a key, and a shift by it is a shift.
//!  2. Every entry a node reads is a node before the loop begins, never a thunk: the mask of the node on top holds the
//!     variables of all nodes below it. An entry it does not read may be anything, and is masked away wherever eight
//!     entries are read at once. There is room to read below: p lies over the context (`DEPTH` words) but in the
//!     context's own loop, which reads single entries. `V_VAR` reads up to 63 entries over p before it knows that it
//!     needs none: the pool ends far over `PMAX`.
//!  3. A key of the memo is: the node (its lowest two bits are 0), in its lowest bit whether it is a wide key, the
//!     binders passed, the level substitution (26 bits: `Levels` gives out no more) if the node has a level parameter
//!     and 0 if not, and the entries of all its variables. It is compared word for word, the hash only finds the place
//!     (it reads four entries of the eight). Which shape a key has (a window, up to eight entries side by side, wide)
//!     depends on node and binders alone, so two shapes never answer each other; the wide ones are marked besides,
//!     because their first words are a place. The loop with levels asks only nodes that have a parameter and hands the
//!     others to the plain one (`.Lfree_*`), whose keys have no level: below them there is nothing to put in.
//!  4. In the context the key is the node, the binders passed and the cell of the lowest variable read: a cell names
//!     all cells below it. `e_force` has put the cells the node reads into `cid` and `pool`.
//!  5. A wide key lies in a ring. Its slot's head holds a number given once in a run; the memo and a waiting frame keep
//!     both, and a slot is marked empty before it is written. A slot used again answers nobody (rule 11).
//!  6. The memo names nodes of the engine: `loop_forget` empties it where these are dropped (`Eng::forget`). The ring
//!     needs nothing: nobody but the memo asks it.
//!  7. The engine's applications have a table of their own (`heap::ATAB`), and nothing else is ever written there: a node
//!     found by its two parts is the application, no tag is looked at. The file's table and the one of the other nodes
//!     hold all kinds: there the tag is compared (rule 13). Two parts of the file: the file's table first, so the node has
//!     the id everybody else finds (rule 4); then the engine's. State 0 knows that the function is no node of the file.
//!     Immediately after insertion the function is fresh. No application can refer to it yet. The fresh
//!     continuation may only look up existing arguments. Any miss requiring more work goes back to state 0
//!     before joining the argument. Each new pair still goes into the first empty slot of the usual probe.
//!     At a fresh continuation the function id is implicit: r10 - NU. Only a return or a call needs it in
//!     eax. The packed pair for every join is in rbp, separate from the operand used to read the facts.
//!     The full pair is still compared, and the file table also checks the tag.
//!  8. A new application, a new binder has the record `facts` gives it; the audit and the shadow build compare them all.
//!     A body with more variables than the mask tells apart, a full table and the narrow build go to Rust.
//!  9. The stack has room: asked at each question that is not in the memo (`V_ROOM`), and each function of Rust asks. In
//!     between one spine goes on it and no more, and `tables::STACK_AT` has room for the longest behind the end.
//! 10. While Rust runs the pool's top is over the entries (`from_loop`), the count of nodes is written back
//!     (`Exprs::neng`) and read again with the size of the table, which Rust may have made larger (`V_LOAD`).
//! 11. At depth 0 a lambda at the head of a spine is applied, read or not, open or closed, as in `e_go_redex` and
//!     `e_go_beta`; deeper it stays. (Not needed for the answer to be equal, but for its form.)
//! 12. The instantiation looks at no budget and no flag, so nothing here is made while a limit was hit (condition 43).
//! 13. A walk ends in time: a check that has missed `LEFT` times, and then `MORE` times at a node that is no chain,
//!     keeps every further key of such a node in `LOST`, which grows and loses nothing, so from there on it is read once
//!     for each depth and each choice of what it reads. The key is the whole question (node, binders, levels if there are
//!     any, every entry), it is emptied where the memo is and at the start of a check. A chain (work under `CHAIN`) has
//!     one argument, or its function, to go on with and no second: its reading ends after its length (and a closed lambda
//!     at its head after what its body does, whose nodes are asked by themselves), so it is never kept and never counts
//!     against the limit (`LOST_MAX`). Nodes with F_WIDE stay outside, as in condition 1.
//! 14. A constant under a level substitution is asked at three places: the small memo (key: node and substitution), the
//!     memo of lists (`Levels::lists_known`; key: list and substitution, the whole of both), the two tables (name and
//!     list, and the tag). What none of them has, `l_leaf` makes. No line of the file is read meanwhile.
//! 15. Nothing unwinds through the loop: a question that the audit makes up and may drop half way goes to `e_sub`.
use crate::clo::*;
use crate::engine::*;
use crate::engine_inst::late8;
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
/// Everything here lies from AT on, each table with its guard page (rule 10): the masks and `Side`, the memo, constants
/// with their levels put in, wide keys, the table of jumps.
pub const AT: usize = 0x3200_0000_0000;
pub(crate) const MASKS: usize = 8192;
const SIDE: usize = MASKS + 512;
const _: () = assert!(SIDE <= 3 * PAGE && std::mem::size_of::<Side>() <= SIDE - MASKS);
pub(crate) const LMB: u32 = bits(if cfg!(oneplace) { 0 } else { 23 }, 4);
/// Misses of one check that go by without a table that grows; a check of `mathlib` has far fewer.
const LEFT: i64 = if cfg!(any(tiny, oneplace)) { 8 } else { 1 << 22 };
/// When they are gone: as many again, of nodes that are no chain.
const MORE: i64 = if cfg!(any(tiny, oneplace)) { 0 } else { LEFT };
/// A node with less work reads one variable, or the levels of one constant, at one place: a chain of applications, nothing
/// but one argument or the function of each changes. Its value takes as many steps as it is long, whatever is remembered.
const CHAIN: u8 = 2;
const LOST_MAX: usize = 1 << 24;
type Lost = std::collections::HashMap<Box<[u32]>, u32>;
static mut LOST_KEYS: Option<Lost> = None;
#[allow(static_mut_refs)]
fn lost() -> &'static mut Lost {
    unsafe { LOST_KEYS.get_or_insert_with(Lost::new) }
}
const LNB: u32 = bits(20, 3);
const WB: u32 = bits(16, 2);
/// Its first two pages hold `SD` and the masks.
pub const IMT: usize = AT + 3 * PAGE;
pub const IMT_BYTES: usize = 64 << LMB;
pub const NCT: usize = behind(IMT + IMT_BYTES, 1 << 24);
/// Keys of more than eight variables: a ring of slots, 32 bytes of head and eight windows. The head holds a number that
/// is never given twice; an entry of the memo, and a frame that will write one, name slot and number, so a slot used
/// again answers nobody (rule 11). The slot being filled has number 0.
pub const NCT_BYTES: usize = 16 << LNB;
pub const WIDE: usize = behind(NCT + NCT_BYTES, 1 << 24);
const WSLOT: usize = 32 + 256;
pub const WIDE_END: usize = WIDE + (WSLOT << WB);
/// Where the loop goes on for a node: by its tag and flags (one word of its record), and by what the loop is doing: its
/// kind (plain, levels, context) and one of five states (`STATES`).
pub const DISP: usize = behind(WIDE_END, 1 << 24);
pub const DISP_BYTES: usize = 8 << 16;
// State 15 continues a fresh application in the loop with levels.
// The other two loops dispatch fresh applications by tag alone.
const STATES: usize = 16;
const FRESH: usize = SIDE + 32 * 8;
const _: () = assert!(FRESH <= 3 * PAGE);
const LNMASK: usize = ((1 << LNB) - 1) * 2;
#[repr(C, align(32))]
pub(crate) struct Side {
    pub mult: [u32; 8],
    // the whole record of a new application in one vector: what it takes from its function, from its argument, and the
    // tag APP with one more argument
    pub keep: [u8; 32],
    pub selx: [u8; 32],
    one: [u8; 32],
    under: [u8; 16], // one variable less: what a body reads outside of its binder
    engine_bits: u64,
    pad: [u8; 8],
    pub hash: u64, // `APP_MUL`
    pub left: i64, // misses this check may still have
    more: i64,     // and those behind them, chains not counted
    end: u64,      // under this the machine's stack may not go
    pub eng: u64,  // &Kernel
    fmask: u64,    // slots of the file's table - 1
    pub amask: u64, // slots of the engine's table of applications - 1
    omask: u64,    // of its table of other nodes
    efull: u64,    // `Exprs::efull`
    pub cm: u64,   // the memo of the context
    d1: u64,       // one binder more in a key
    wk: u64,       // free slot of the wide keys
    ser: u64,      // the last number given
    lists: u64,    // `Levels::lists_known`
    // audit: `l_wrong`
    dice: u64,
    asking: u64,
    asked: u64,
}
const SD: *mut Side = (IMT - SIDE) as *mut Side;
pub(crate) const fn so(f: usize) -> i64 {
    f as i64 - SIDE as i64
}

const DMAX: u32 = MASK_BITS - 2; // a body at this depth + 1 is still read here

pub(crate) fn loop_setup(cm: *mut [u32; 4]) {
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
            // mask, head, cell, range, flags & F_JOIN, nargs, work; a, b, c and tag are 0
            keep: [
                255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255,
                255, 255, 0, F_JOIN, 255, 255,
            ],
            // the same without head and nargs: those come from the function alone
            selx: [
                255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255,
                255, 0, F_JOIN, 0, 255,
            ],
            one: [
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, APP, 0, 1, 0,
            ],
            under: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            engine_bits: E0 as u64 | (E0 as u64) << 32,
            pad: [0; 8],
            hash: APP_MUL,
            left: LEFT,
            more: MORE,
            end: u64::MAX,
            eng: 0,
            fmask: 0,
            amask: 0,
            omask: 0,
            efull: 0,
            cm: cm as u64,
            d1: 1 << 32,
            wk: WIDE as u64,
            ser: 0,
            lists: 0,
            dice: 1,
            asking: 0,
            asked: 0,
        };
        std::ptr::copy_nonoverlapping(
            lke_doors.as_ptr().add(STATES * 32), (IMT - FRESH) as *mut u64, 32,
        );
        let to = DISP as *mut u64;
        for flags in 0..256 {
            for s in 0..STATES {
                for tag in 0..16 {
                    *to.add(flags << 8 | s << 4 | tag) = lke_doors[s * 32 + (flags & F_LP as usize) * 16 + tag]
                }
            }
        }
    }
}
/// The size of the file's table: told when the first question comes and whenever it changes.
pub(crate) fn loop_ftab(slots: usize) {
    unsafe { (*SD).fmask = slots as u64 - 1 }
}
/// The memo of lists of levels: told when the first question comes; it is never moved, `l_judge` asks.
pub(crate) fn loop_lists(at: *const (u64, u32)) {
    unsafe { (*SD).lists = at as u64 }
}
/// The same for the engine's two tables (applications, other nodes), and the first id for which the first is too full.
pub(crate) fn loop_tables(atab: usize, etab: usize, efull: u32) {
    unsafe { ((*SD).amask, (*SD).omask, (*SD).efull) = (atab as u64 - 1, etab as u64 - 1, efull as u64) }
}
/// How far down the machine's stack may go (`Engine::sp_min`): told whenever it changes.
pub(crate) fn loop_stack(end: usize) {
    unsafe { (*SD).end = end as u64 }
}
/// No loop runs (a question begins).
#[inline(always)]
pub(crate) fn loop_begin() {
    unsafe {
        if (*SD).left < 0 {
            lost().clear()
        }
        ((*SD).left, (*SD).more) = (LEFT, MORE);
    }
    #[cfg(any(audit, shadow))]
    unsafe {
        (*SD).asking = 0
    }
}
/// The test builds: is anything left in the machine's own memos?
#[cfg(any(audit, tiny))]
pub(crate) fn loop_holds_nothing() -> bool {
    let zero = |at: usize, len: usize| (0..len / 8).all(|i| unsafe { *(at as *const u64).add(i) } == 0);
    lost().is_empty() && zero(IMT, IMT_BYTES) && zero(NCT, NCT_BYTES)
}
/// The engine's nodes are gone. The numbers of the wide keys go on.
pub(crate) fn loop_forget() {
    lost().clear();
    clear(IMT, IMT_BYTES);
    clear(NCT, NCT_BYTES)
}
#[cfg(any(audit, shadow))]
pub(crate) fn asked() -> u64 {
    unsafe { (*SD).asked }
}
extern "C" {
    // the value of node n under d binders. p: address of variable 0 (outside of the d binders). x: the level substitution,
    // in the context the address of the cell of variable 0
    fn lke_val_plain(k: *mut Kernel, n: u64, p: *const u32, x: u64, d: u64) -> u32;
    fn lke_val_levels(k: *mut Kernel, n: u64, p: *const u32, x: u64, d: u64) -> u32;
    fn lke_val_context(k: *mut Kernel, n: u64, p: *const u32, x: u64, d: u64) -> u32;
    static lke_doors: [u64; STATES * 32 + 32];
}
#[repr(C)]
struct Spine {
    y: u64,
    // the machine's stack without the arguments and the 0 under them
    sp: *const u64,
}
/// The machine code asks for something of Rust: the entries up to p stay below the pool's top meanwhile, and the depth
/// is looked at (every recursion of the loop goes through here or through its own question).
#[inline(always)]
fn from_loop<T>(k: &mut Kernel, p: *const u32, f: impl FnOnce(&mut Kernel) -> T) -> T {
    let (p0, over) = (k.en.ptop, (p as usize + 4).wrapping_sub(POOL_AT) / 4);
    if over <= PMAX as usize + (1 << 17) {
        k.en.ptop = p0.max(over as u32)
    }
    k.e_deep();
    let y = f(k);
    k.en.ptop = p0;
    y
}
#[inline(never)]
unsafe extern "C" fn v_leaf(k: *mut Kernel, n: u32, ls: u32) -> u32 {
    let k = the_kernel(k);
    k.e_deep();
    k.l_leaf(n, ls)
}
#[inline(never)]
unsafe extern "C" fn v_app(k: *mut Kernel, key: u64) -> u32 {
    let k = the_kernel(k);
    k.e_deep();
    k.mk_app(key as u32, (key >> 32) as u32)
}
#[inline(never)]
unsafe extern "C" fn v_bind(k: *mut Kernel, key: u64, tag: u32) -> u32 {
    let k = the_kernel(k);
    k.e_deep();
    k.ex.mk(tag as u8, key as u32, (key >> 32) as u32, 0, false)
}
/// The body n of a binder lies too deep for the mask: the recursion reads it, under d binders.
#[inline(never)]
unsafe extern "C" fn v_deep(k: *mut Kernel, n: u32, d: u32, p: *const u32, ls: u32) -> u32 {
    let k = the_kernel(k);
    from_loop(k, p, |k| k.e_sub(n, p, ls, d))
}
#[inline(never)]
unsafe extern "C" fn v_other<const K: u8>(k: *mut Kernel, n: u32, d: u32, p: *const u32, ls: u32) -> u32 {
    let k = the_kernel(k);
    from_loop(k, p, |k| k.l_other::<K>(n, d, p, ls))
}
#[inline(never)]
unsafe extern "C" fn v_beta<const K: u8>(k: *mut Kernel, v: u32, t: *const u64, p: *const u32, ls: u32) -> Spine {
    let k = the_kernel(k);
    from_loop(k, p, |k| k.l_beta::<K>(v, t, p, ls))
}
#[inline(never)]
unsafe extern "C" fn v_redex<const K: u8>(k: *mut Kernel, n: u32, t: *const u64, p: *const u32, ls: u32) -> Spine {
    let k = the_kernel(k);
    from_loop(k, p, |k| k.l_redex::<K>(n, t, p, ls))
}
/// This check has missed too often: is the question in the table that grows? 0: no.
#[inline(never)]
unsafe extern "C" fn v_lost(k: *mut Kernel, n: u32, d: u32, p: *const u32, ls: u32) -> u32 {
    let k = the_kernel(k);
    from_loop(k, p, |k| lost().get(&k.l_key(n, d, p, ls)).copied().unwrap_or(0))
}
/// Its answer y goes there. dy: d, and y in the high half
#[inline(never)]
unsafe extern "C" fn v_keep(k: *mut Kernel, n: u32, dy: u64, p: *const u32, ls: u32) {
    let k = the_kernel(k);
    if lost().len() >= LOST_MAX {
        limit("one check makes too many terms")
    }
    lost().insert(k.l_key(n, dy as u32, p, ls), (dy >> 32) as u32);
}
#[inline(never)]
unsafe extern "C" fn v_too_deep(_: *mut Kernel) -> ! {
    limit("too deep")
}
#[inline(never)]
unsafe extern "C" fn v_nobody(_: *mut Kernel) -> ! {
    limit("the loop reads what is no node")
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
            if r.mask < 256 {
                let late = unsafe { late8(p) } & r.mask;
                if late != 0 {
                    // mostly it is one
                    if late & (late - 1) == 0 {
                        self.e_late(p, late.trailing_zeros())
                    } else {
                        self.e_slots(p, late)
                    }
                }
            } else {
                self.e_slots_wide(p, r.mask)
            }
        }
        // a question that the audit made up may be dropped half way, and nothing can unwind through the machine code
        #[cfg(audit)]
        if crate::engine_audit::MADE_UP.get() {
            return self.e_sub(n, p, ls, 0);
        }
        let had = self.ex.neng;
        let y = unsafe {
            if ls != 0 && r.flags & F_LP != 0 {
                lke_val_levels(self, n as u64, p, ls as u64, 0)
            } else {
                lke_val_plain(self, n as u64, p, 0, 0)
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
        #[cfg(audit)]
        self.l_ctx_filled(r, p);
        if r.flags & F_WIDE != 0 {
            return self.e_sub_ctx(n, p, 0);
        }
        if r.tag == BVAR {
            return unsafe { *p.sub(r.a as usize) };
        }
        #[cfg(audit)]
        if crate::engine_audit::MADE_UP.get() {
            return self.e_sub_ctx(n, p, 0);
        }
        let had = self.ex.neng;
        let y = unsafe { self.l_val::<2>(n, 0, p, 0) };
        self.l_judge(n, p, 0, y, had);
        y
    }
    /// Audit build: `pool` has the node of each variable that r reads in the context, and not that of another cell. The
    /// recursion that judges the loop reads the same places, so it would not see a wrong one.
    #[cfg(audit)]
    fn l_ctx_filled(&self, r: &Rec, p: *const u32) {
        let top = (p as usize - self.en.pool.as_ptr() as usize) / 4;
        for i in (0..r.extent() as usize).filter(|&i| i >= crate::heap::MASK_BITS as usize || r.mask >> i & 1 != 0) {
            let id = self.cl.chain[top - i];
            if self.en.cid[top - i] != id || self.cl.cells[id as usize].node != self.en.pool[top - i] {
                limit("AUDIT: a node is made in the context, and `pool` has not the node of a variable it reads")
            }
        }
    }
    /// Audit and shadow build: the recursion says the same, and the records of the applications made meanwhile (nodes
    /// from `had` on) are what `facts` says.
    #[cfg(any(audit, shadow))]
    #[inline(never)]
    pub(crate) fn l_judge(&mut self, n: u32, p: *const u32, ls: u32, y: u32, had: u32) {
        #[cfg(audit)]
        if self.audit_skip() {
            return;
        }
        for id in ids(had, self.ex.neng) {
            if !self.ex.made_right(id) {
                limit("AUDIT: the loop made a wrong node")
            }
        }
        if unsafe { (*SD).lists } != self.lv.lists_known() as u64 || self.ex.reading {
            limit("AUDIT: the loop asks another memo of lists, or it runs while a node is read")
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

    /// The value of any node under d binders, d <= DMAX + 1.
    #[inline(always)]
    unsafe fn l_val<const K: u8>(&mut self, n: u32, d: u32, p: *const u32, ls: u32) -> u32 {
        match K {
            0 => lke_val_plain(self, n as u64, p, 0, d as u64),
            1 => lke_val_levels(self, n as u64, p, ls as u64, d as u64),
            _ => {
                let cell = self.en.cid.as_ptr() as u64 + (p as u64 - self.en.pool.as_ptr() as u64);
                lke_val_context(self, n as u64, p, cell, d as u64)
            }
        }
    }
    /// A projection or a `let` under d binders.
    #[inline(never)]
    unsafe fn l_other<const K: u8>(&mut self, n: u32, d: u32, p: *const u32, ls: u32) -> u32 {
        let r = nd(n);
        match r.tag {
            PROJ => {
                let v = self.l_val::<K>(r.c, d, p, ls);
                self.e_proj(r.a, r.b, v)
            }
            LET => {
                let a = self.l_val::<K>(r.a, d, p, ls);
                let v = self.l_val::<K>(r.b, d, p, ls);
                let b = if d > DMAX { self.e_sub(r.c, p, ls, d + 1) } else { self.l_val::<K>(r.c, d + 1, p, ls) };
                self.mk_let(a, v, b)
            }
            _ => limit("the loop reads what is no node"),
        }
    }
    /// The whole question, for the table that grows.
    #[inline(never)]
    unsafe fn l_key(&self, n: u32, d: u32, p: *const u32, ls: u32) -> Box<[u32]> {
        let r = nd(n);
        let mut k = vec![n, d, if r.flags & F_LP != 0 { ls } else { 0 }];
        let mut m = r.mask >> d;
        while m != 0 {
            k.push(*p.sub(m.trailing_zeros() as usize));
            m &= m - 1
        }
        k.into_boxed_slice()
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
        let key = n as u64 | (ls as u64) << 32;
        *((NCT as *mut u64).add(app_hash(key) & LNMASK) as *mut [u64; 2]) = [key, y as u64];
        y
    }
    /// The arguments on the machine's stack, the first one at t, down to a 0, read into the pool; how many, and the
    /// stack without them.
    #[inline(always)]
    unsafe fn l_args<const K: u8>(&mut self, mut t: *const u64, p: *const u32, ls: u32) -> (u32, *const u64) {
        let mut k = 0;
        loop {
            let b = *t as u32;
            t = t.add(1);
            if b == 0 {
                return (k, t);
            }
            // in the context its own loop: it has the better key, and under the pool nothing may be read (condition 2)
            let x = if K == 2 { self.l_ctx(b, p) } else { self.l_inst::<false>(b, p, ls) };
            self.e_push_pool(x);
            k += 1;
        }
    }
    /// The lambda v applied to the arguments on the stack.
    #[inline(never)]
    unsafe fn l_beta<const K: u8>(&mut self, v: u32, t: *const u64, p: *const u32, ls: u32) -> Spine {
        let p0 = self.en.ptop;
        let (k, sp) = self.l_args::<K>(t, p, ls);
        let y = self.e_beta(v, p0, k);
        self.en.ptop = p0;
        Spine { y: y as u64, sp }
    }
    /// The lambda n, not read yet, applied to the arguments on the stack: its body is read with them behind the
    /// environment, no lambda is built (`e_go_redex`).
    #[inline(never)]
    unsafe fn l_redex<const K: u8>(&mut self, n: u32, t: *const u64, p: *const u32, ls: u32) -> Spine {
        let p0 = self.en.ptop;
        let have = nd(n).extent();
        for i in (0..have).rev() {
            self.e_push_pool(*p.sub(i as usize))
        }
        let (k, sp) = self.l_args::<K>(t, p, ls);
        let (mut b, mut j) = (nd(n).b, 1);
        while j < k && nd(b).tag == LAM {
            b = nd(b).b;
            j += 1
        }
        let v = self.e_inst_c(b, p0, have + j, ls);
        let y = if j < k { self.e_beta(v, p0 + have + j, k - j) } else { v };
        self.en.ptop = p0;
        Spine { y: y as u64, sp }
    }
}

std::arch::global_asm!(crate::heap::node_hash!(), r#"
# what the loop has in its registers and neither Rust nor an entry leaves there: r8, r10, r11, rdi, rdx, ymm6, ymm7
.macro V_LOAD
    movabs r8, {nodes}
    mov rcx, [r14 + {s_eng}]
    mov r10d, [rcx + {neng}]
    mov r11, [r14 + {s_amask}]
    movabs rdi, {atab_at}
    movabs rdx, {mul}
    vmovdqa ymm6, [r14 + {s_keep}]
    vmovdqa ymm7, [r14 + {s_selx}]
.endm
# ---- Rust does it: rsi, rdx, rcx, r8 are its arguments, eax the answer
.macro V_RUST f
    push r9
    mov rdi, [r14 + {s_eng}]
    mov [rdi + {neng}], r10d
    mov rbp, rsp
    and rsp, -16
    vzeroupper
    call \f
    mov rsp, rbp
    pop r9
    V_LOAD
    mov eax, eax
.endm
# the level substitution as an argument
.macro V_LS m
.if \m == 1
    mov r8, r12
    shr r8, 32
.else
    xor r8d, r8d
.endif
.endm
# node rbx: on by its tag and flags. States of a kind: 0 an argument, the function so far is of the engine; 1 an argument, nobody knows; 2 the function part of a spine on the way down; 3 any node whose value is wanted; 4 a node to be made from its parts
.macro V_GO how m st
    movzx ecx, word ptr [r8 + rbx*8 + {o_tag}]
    \how qword ptr [r14 + rcx*8 + {disp} + 128 * (5 * \m + \st)]
.endm
# the next argument
.macro V_NEXT m st
    pop rbx
    V_GO jmp \m \st
.endm
# ---- rbp = function | (argument << 32). Neither move destroys the argument.
# V_JOIN1 keeps the argument in rbx. V_JOIN2 keeps both words, in rbx and
# rax, probing with esi. On a hit the returned id always goes into eax.
# Input ids are zero extended. RORX with a count of 32 therefore produces
# exactly the high half of the packed pair, leaving the operand intact.
.macro V_PROBE m
    mulx rcx, rcx, rbp
    and ecx, r11d
    mov eax, [rdi + rcx*4]
    cmp [r8 + rax*8 + 8], rbp
    jne .Lcoll_\m
    V_NEXT \m 0
.endm
.macro V_JOIN1 m st
    rorx rbp, rbx, 32
    or rbp, rax
.if \st == 1
    test [r14 + {s_engine_bits}], rbp
    jz .Lfile_\m
.endif
    V_PROBE \m
.endm
.macro V_JOIN2 m st
    pop rbx
    rorx rbp, rax, 32
    or rbp, rbx
.if \st == 1
    test [r14 + {s_engine_bits}], rbp
    jz .Lfile_ret_\m
.endif
    mulx rcx, rcx, rbp
    and ecx, r11d
    mov esi, [rdi + rcx*4]
    cmp [r8 + rsi*8 + 8], rbp
    jne .Lcoll_ret_\m
    mov eax, esi
    V_NEXT \m 0
.endm
# the value of the constant or sort rbx under the level substitution: rsi its key, rcx its place
.macro V_LEAFAT
    lea rsi, [r12 + rbx]
    mulx rcx, rcx, rsi
    and ecx, {lnmask}
.endm
.macro V_LEAF to miss
    V_LEAFAT
    cmp [r14 + rcx*8 + {nct}], rsi
    jne \miss
    mov \to, [r14 + rcx*8 + {nct} + 8]
.endm
# rax the constant with the two words rbp and the hash rcx, if `tab` has it
.macro V_CONST tab mask miss
    movabs rdi, \tab
    mov r11, [r14 + \mask]
    mov esi, ecx
    and esi, r11d
1:  mov eax, [rdi + rsi*4]
    test eax, eax
    jz \miss
    cmp [r8 + rax*8 + 8], rbp
    jne 2f
    cmp byte ptr [r8 + rax*8 + {o_tag}], {cons}
    je .Lleaf_is
2:  inc esi
    and esi, r11d
    jmp 1b
.endm
# the value of variable rbx: the entry, or itself where a binder passed binds it
.macro V_VAR to
    mov rcx, r13
    sub rcx, [r8 + rbx*8 + 8]
    cmovbe \to, [r9 + rcx*4]
.endm
# ---- the memo's place for window ymm0 and key word rbp; the window stands under the stack then
.macro V_PLACE
    vmovdqu [rsp - 32], ymm0
    mulx rax, rax, rbp
    crc32 rax, qword ptr [rsp - 16]
    crc32 rax, qword ptr [rsp - 8]
    and eax, {imask}
.endm
.macro V_SAME miss
    cmp [r14 + rax + 32], rbp
    jne \miss
    vpxor ymm1, ymm0, [r14 + rax]
    vptest ymm1, ymm1
    jnz \miss
    mov eax, [r14 + rax + 40]
    ret
.endm
.macro V_WRITE
    pop rcx
    pop rbp
    vmovdqu ymm0, [rsp]
    add rsp, 32
    vmovdqa [r14 + rcx], ymm0
    mov [r14 + rcx + 32], rbp
    mov [r14 + rcx + 40], eax
    ret
.endm
.macro V_WRITEC
    pop rcx
    pop rbp
    mov [r12 + rcx], rbp
    mov [r12 + rcx + 8], r13d
    mov [r12 + rcx + 12], eax
    ret
.endm
# a miss: is there room for one more?
.macro V_ROOM m back
    dec qword ptr [r14 + {s_left}]
    js .Llost_\m
.ifnb \back
\back:
.endif
    cmp rsp, [r14 + {s_end}]
    jb .Ltoo_deep
.endm
# ---- a node that changes, rbx: the memo is asked, and a miss makes it (\kind: app or oth)
.macro V_ASK m kind
    .p2align 4
.Lask_\m\()_\kind:
.if \m == 2
    # the cell of the lowest variable names all of them, at any depth
    shrx rax, [r8 + rbx*8], r13
    tzcnt rcx, rax
    neg rcx
    mov eax, [r15 + rcx*4]
    shl rax, 32
    or rax, rbx
    mov ecx, r13d
    crc32 rcx, rax
    and ecx, {cmask}
    cmp [r12 + rcx], rax
    jne 1f
    cmp [r12 + rcx + 8], r13d
    jne 1f
    mov eax, [r12 + rcx + 12]
    ret
1:  push rax
    push rcx
    V_ROOM \m
    call .Lbody_\m\()_\kind
    V_WRITEC
.else
    # Use the unshifted window for byte masks, matching LKE_FASK in engine_force.
    shrx rax, [r8 + rbx*8], r13
    cmp rax, 255
    ja .Lshift\@
    shl eax, 5
    vmovdqu ymm0, [r9 - 28]
.Lmasked\@:
    vpand ymm0, ymm0, [r14 + rax - {masks}]
    lea rbp, [r15 + rbx]
    V_PLACE
    V_SAME 1f
1:  sub rsp, 32
    push rbp
    push rax
    V_ROOM \m
    call .Lbody_\m\()_\kind
    V_WRITE
.endif
.if \m != 2
.Lshift\@:
    tzcnt rcx, rax
    shrx rax, rax, rcx
    cmp rax, 255
    ja .Lfar_\m
    shl eax, 5
    neg rcx
    vmovdqu ymm0, [r9 + rcx*4 - 28]
    jmp .Lmasked\@
.endif
.endm
# Inline a hit and keep the original argument kind on a miss.
.macro V_INLINE_ARG m st kind plain=0
    # Keep the function in rax on a hit. Scratch rsi holds the
    # context key or the byte offset of the eight-lane memo entry.
.if \m == 2
    shrx rsi, [r8 + rbx*8], r13
    tzcnt rcx, rsi
    neg rcx
    mov esi, [r15 + rcx*4]
    shl rsi, 32
    or rsi, rbx
    mov ecx, r13d
    crc32 rcx, rsi
    and ecx, {cmask}
    cmp [r12 + rcx], rsi
    jne .Largmiss\@
    cmp [r12 + rcx + 8], r13d
    jne .Largmiss\@
    mov ebx, [r12 + rcx + 12]
.else
    shrx rsi, [r8 + rbx*8], r13
    cmp rsi, 255
    ja .Lshift\@
    shl esi, 5
    vmovdqu ymm0, [r9 - 28]
.Lmasked\@:
    vpand ymm0, ymm0, [r14 + rsi - {masks}]
    # For level-free children only the binder depth belongs to the key.
.if \plain
    mov rbp, r13
    shl rbp, 32
    or rbp, rbx
.else
    lea rbp, [r15 + rbx]
.endif
    # V_PLACE shifted by one word. Leave room for the function
    # above the key, in case this probe has to build its argument.
    vmovdqu [rsp - 40], ymm0
    mulx rsi, rsi, rbp
    crc32 rsi, qword ptr [rsp - 24]
    crc32 rsi, qword ptr [rsp - 16]
    and esi, {imask}
    cmp [r14 + rsi + 32], rbp
    jne .Largmiss\@
    vpxor ymm1, ymm0, [r14 + rsi]
    vptest ymm1, ymm1
    jnz .Largmiss\@
    mov ebx, [r14 + rsi + 40]
.endif
.if \st == 2
    jmp .Lstay_\m\()_2
.else
    V_JOIN1 \m \st
.endif
.Largmiss\@:
    # Restore the original frame layout before a call or depth check.
.if \st == 2
    lea eax, [r10 - {nu}]
.endif
    push rax
    dec qword ptr [r14 + {s_left}]
    js .Larglost\@
.if \m != 2
    sub rsp, 32
    push rbp
    push rsi
.else
    push rsi
    push rcx
.endif
    cmp rsp, [r14 + {s_end}]
    jb .Ltoo_deep
.if \plain
    push r15
    mov r15, r13
    shl r15, 32
    call .Lbody_0_\kind
    pop r15
.else
    call .Lbody_\m\()_\kind
.endif
    pop rcx
    pop rbp
.if \m != 2
    vmovdqu ymm0, [rsp]
    add rsp, 32
    vmovdqa [r14 + rcx], ymm0
    mov [r14 + rcx + 32], rbp
    mov [r14 + rcx + 40], eax
.else
    mov [r12 + rcx], rbp
    mov [r12 + rcx + 8], r13d
    mov [r12 + rcx + 12], eax
.endif
    V_JOIN2 \m \st
.Larglost\@:
    # The ordinary miss handler counts this miss itself.
    inc qword ptr [r14 + {s_left}]
    mov rax, rsi
.if \plain
    push r15
    mov r15, r13
    shl r15, 32
    call .Lmiss_0
    pop r15
.else
    call .Lmiss_\m
.endif
    V_JOIN2 \m \st
.if \m != 2
.Largfar\@:
    # Lfar recomputes the window from rbx and r13.
.if \st == 2
    lea eax, [r10 - {nu}]
.endif
    push rax
.if \plain
    push r15
    mov r15, r13
    shl r15, 32
    call .Lfar_0
    pop r15
.else
    call .Lfar_\m
.endif
    V_JOIN2 \m \st
.endif
.if \m != 2
.Lshift\@:
    tzcnt rcx, rsi
    shrx rsi, rsi, rcx
    cmp rsi, 255
    ja .Largfar\@
    shl esi, 5
    neg rcx
    vmovdqu ymm0, [r9 + rcx*4 - 28]
    jmp .Lmasked\@
.endif
.endm
.macro V_ARGK m st kind
.L\kind\()_\m\()_\st:
    cmp [r8 + rbx*8 + {o_range}], r13w
    jbe .Lstay_\m\()_\st
.if \m == 1
    V_INLINE_ARG 1 \st \kind 1
.L\kind\()_lp_\st:
    V_INLINE_ARG 1 \st \kind
.else
    V_INLINE_ARG \m \st \kind
.endif
.endm
# any node rbx whose value is wanted
.macro V_VALK m kind
.Lv\kind\()_\m:
    cmp [r8 + rbx*8 + {o_range}], r13w
    jbe .Lvstay_\m
.if \m == 1
    # no level parameter below: from here on it is the plain kind
.Lfree_\kind:
    push r15
    mov r15, r13
    shl r15, 32
    call .Lask_0_\kind
    pop r15
    ret
    V_ASK 1 \kind
.else
    V_ASK \m \kind
.endif
.endm
# ---- an argument rbx for the function rax
.macro V_ARG m st
    .p2align 4
.Lstay_\m\()_\st:
    V_JOIN1 \m \st
.Lvar_\m\()_\st:
    V_VAR ebx
    V_JOIN1 \m \st
    V_ARGK \m \st app
    V_ARGK \m \st oth
.if \m == 1
.Lleaf_\st:
    V_LEAF ebx 1f
    V_JOIN1 1 \st
1:  push rax
    call .Lleaf_new
    V_JOIN2 1 \st
.endif
.endm
# the lambda at the head applied to the arguments on the stack, down to the 0; then back to who asked for the spine
.macro V_SPINE f m
    mov rsi, rbx
    mov rdx, rsp
    push r9
    mov rcx, r9
    V_LS \m
    mov rdi, [r14 + {s_eng}]
    mov [rdi + {neng}], r10d
    mov rbp, rsp
    and rsp, -16
    vzeroupper
    call \f
    mov r9, [rbp]
    mov rsp, rdx
    V_LOAD
    mov eax, eax
    ret
.endm
# ymm3 is the masked function, ymm2 the masked argument, rbp the complete key.
# Only the tag differs when the function is the preceding fresh application:
# OR with APP sets it either way. The sum contributes only nargs and work.
.macro V_COMMIT m
    vpor ymm2, ymm2, [r14 + {s_one}]
    vpor ymm1, ymm3, ymm2
    vpmaxuw ymm4, ymm3, ymm2
    vpaddusb ymm5, ymm3, ymm2
    vpblendw ymm3, ymm1, ymm4, 0x30
    vpblendw ymm3, ymm3, ymm5, 0x80
    vmovdqa [r8 + r10*8], ymm3
    mov [r8 + r10*8 + 8], rbp
    add r10d, {nu}
    # The fresh continuation knows its function without a register.
    pop rbx
.if \m == 1
    movzx ecx, word ptr [r8 + rbx*8 + {o_tag}]
    jmp qword ptr [r14 + rcx*8 + {disp} + 128 * 15]
.else
    movzx ecx, byte ptr [r8 + rbx*8 + {o_tag}]
    jmp qword ptr [r14 + rcx*8 - {fresh} + 64 * \m]
.endif
.endm
.macro V_KIND m name other beta redex
# ================ entries
    .globl lke_val_\name
    .globl lke_enter_\name
    .globl lke_door_\name
    .p2align 6
lke_val_\name:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov ebx, esi
    mov r9, rdx
    mov r13, r8
    movabs r14, {imt}
    mov [r14 + {s_eng}], rdi
.if \m == 2
    mov r15, rcx
    mov r12, [r14 + {s_cm}]
.else
    mov r15, r8
    shl r15, 32
.if \m == 1
    mov r12, rcx
    shl r12, 32
    shl rcx, 38
    or r15, rcx
.endif
.endif
    V_LOAD
    # all registers are set, and the six are on the stack
lke_door_\name:
    V_GO call \m 3
.Ldone_\m:
    mov rcx, [r14 + {s_eng}]
    mov [rcx + {neng}], r10d
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    vzeroupper
    ret
    # the same behind the memo's question. Its key word and its place are in rbp and rax, the window in ymm0; in the context key and place in rax and rcx
lke_enter_\name:
    call .Lmiss_\m
    jmp .Ldone_\m
.Lmiss_\m:
.if \m == 2
    push rax
    push rcx
.else
    sub rsp, 32
    vmovdqu [rsp], ymm0
    push rbp
    push rax
.endif
    V_ROOM \m .Lgo_\m
    V_GO call \m 4
.Lwrite_\m:
.if \m == 2
    V_WRITEC
.else
    V_WRITE
.endif
    # this check has missed too often: a chain is made as before; of the others every key is kept, once `MORE` of them have
    # missed, too
.Llost_\m:
    cmp byte ptr [r8 + rbx*8 + {o_work}], {chain}
    jb .Lgo_\m
    dec qword ptr [r14 + {s_more}]
    jns .Lgo_\m
    push rbx
    mov rsi, rbx
    mov rdx, r13
    mov rcx, r9
    V_LS \m
    V_RUST {v_lost}
    pop rbx
    test eax, eax
    je 1f
.if \m == 2
    add rsp, 16
.else
    add rsp, 48
.endif
    ret
1:  push rbx
    V_GO call \m 4
    pop rbx
    push rax
    mov rsi, rbx
    mov rdx, rax
    shl rdx, 32
    or rdx, r13
    mov rcx, r9
    V_LS \m
    V_RUST {v_keep}
    pop rax
    jmp .Lwrite_\m
# ================ the value of any node
.Lvstay_\m:
    mov eax, ebx
    ret
.Lvvar_\m:
    mov eax, ebx
    V_VAR eax
    ret
    V_VALK \m app
    V_VALK \m oth
.if \m == 1
.Lvleaf:
    V_LEAF eax .Lleaf_new
    ret
# not in the small memo: a constant's list with its levels put in, if the memo of lists knows it, then the constant with
# that list, if there is one (as `mk_any` looks it up); what is made and every sort goes to Rust (`l_leaf`)
.Lleaf_new:
    cmp byte ptr [r8 + rbx*8 + {o_tag}], {cons}
    jne .Lleaf_rust
    mov ecx, [r8 + rbx*8 + 12]
    or rcx, r12
    mov rax, rcx
    imul rax, rdx
    shr rax, {list_shift}
    shl eax, 4
    add rax, [r14 + {s_lists}]
    cmp [rax], rcx
    jne .Lleaf_rust
    mov ecx, [r8 + rbx*8 + 8]
    mov ebp, [rax + 8]
    shl rbp, 32
    or rbp, rcx
    NODE_HASH rbp
    V_CONST {ftab_at}, {s_fmask}, 1f
1:  V_CONST {etab_at}, {s_omask}, .Lleaf_rust
.Lleaf_is:
    V_LEAFAT
    mov [r14 + rcx*8 + {nct}], rsi
    mov [r14 + rcx*8 + {nct} + 8], rax
    movabs rdi, {atab_at}
    mov r11, [r14 + {s_amask}]
    ret
.Lleaf_rust:
    mov rsi, rbx
    mov rdx, r12
    shr rdx, 32
    V_RUST {v_leaf}
    ret
.endif
# ================ a spine: down to a part that stays
    .p2align 4
.Lbody_\m\()_app:
    push 0
.Ldown_\m:
    mov eax, [r8 + rbx*8 + 12]
    push rax
    mov ebx, [r8 + rbx*8 + 8]
    V_GO jmp \m 2
.Ldapp_\m:
    cmp [r8 + rbx*8 + {o_range}], r13w
    ja .Ldown_\m
    # a prefix that stays; at depth 0 with a lambda at its head: down to the lambda
    mov eax, ebx
    test r13d, r13d
    jne 1f
    mov ecx, [r8 + rbx*8 + {o_head}]
    cmp byte ptr [r8 + rcx*8 + {o_tag}], {lam}
    je 2f
1:  V_NEXT \m 1
2:  mov eax, [r8 + rbx*8 + 12]
    push rax
    mov ebx, [r8 + rbx*8 + 8]
    cmp byte ptr [r8 + rbx*8 + {o_tag}], {app}
    je 2b
.Lredex_\m:
    V_SPINE \redex \m
.Lbeta_\m:
    mov ebx, eax
    V_SPINE \beta \m
.Ldvar_\m:
    mov eax, ebx
    V_VAR eax
    test r13d, r13d
    jne 1f
    cmp byte ptr [r8 + rax*8 + {o_tag}], {lam}
    je .Lbeta_\m
1:  V_NEXT \m 1
.Ldlam_\m:
    # at depth 0 a lambda at the head is applied, whether it stays or not
    test r13d, r13d
    je .Lredex_\m
.Ldoth_\m:
    cmp [r8 + rbx*8 + {o_range}], r13w
    jbe .Ldstay_\m
.if \m == 1
    call .Lfree_oth
.else
    call .Lask_\m\()_oth
.endif
    V_NEXT \m 1
.Ldstay_\m:
    mov eax, ebx
    V_NEXT \m 1
.if \m == 1
.Ldlam_lp:
    test r13d, r13d
    je .Lredex_1
.Ldoth_lp:
    call .Lask_1_oth
    V_NEXT 1 1
.Ldleaf:
    V_LEAF eax 1f
    V_NEXT 1 1
1:  call .Lleaf_new
    V_NEXT 1 1
.endif
# ================ and the arguments, the last one down first
    V_ARG \m 0
    V_ARG \m 1
    V_ARGK \m 2 app
    V_ARGK \m 2 oth
.if \m == 1
.Lleaf_2:
    V_LEAF ebx 1f
    jmp .Lstay_1_2
1:  lea eax, [r10 - {nu}]
    push rax
    call .Lleaf_new
    V_JOIN2 1 0
.endif
.Lcoll_\m:
    test eax, eax
    je .Lnew_\m
    inc ecx
    and ecx, r11d
    mov eax, [rdi + rcx*4]
    cmp [r8 + rax*8 + 8], rbp
    jne .Lcoll_\m
    V_NEXT \m 0
    .p2align 4
.Lnew_\m:
.if {makes}
    cmp r10d, [r14 + {s_efull}]
    jae .Lgrow_\m
    mov [rdi + rcx*4], r10d
    mov eax, ebp
    vpand ymm3, ymm6, [r8 + rax*8]
    vpand ymm2, ymm7, [r8 + rbx*8]
    V_COMMIT \m
.else
    jmp .Lgrow_\m
.endif
    # After an argument returned: function in rbx, argument in rax.
.Lcoll_ret_\m:
    test esi, esi
    je .Lnew_ret_\m
    inc ecx
    and ecx, r11d
    mov esi, [rdi + rcx*4]
    cmp [r8 + rsi*8 + 8], rbp
    jne .Lcoll_ret_\m
    mov eax, esi
    V_NEXT \m 0
    .p2align 4
.Lnew_ret_\m:
.if {makes}
    cmp r10d, [r14 + {s_efull}]
    jae .Lgrow_\m
    mov [rdi + rcx*4], r10d
    vpand ymm3, ymm6, [r8 + rbx*8]
    vpand ymm2, ymm7, [r8 + rax*8]
    V_COMMIT \m
.else
    jmp .Lgrow_\m
.endif
    # r10 - NU and ymm3 still name the APP just inserted. No allocation
    # happened in V_VAR or a successful memo probe. Reuse its facts,
    # and search for the first empty slot without loading occupied nodes.
    .p2align 4
.Lvar_\m\()_2:
    V_VAR ebx
.Lstay_\m\()_2:
.if {makes}
    vpand ymm2, ymm7, [r8 + rbx*8]
    rorx rbp, rbx, 32
    lea rbp, [rbp + r10 - {nu}]
    mulx rcx, rcx, rbp
1:  and ecx, r11d
    cmp dword ptr [rdi + rcx*4], 0
    jne 2f
    cmp r10d, [r14 + {s_efull}]
    jae .Lgrow_\m
    mov [rdi + rcx*4], r10d
    V_COMMIT \m
2:  inc ecx
    jmp 1b
.else
    lea eax, [r10 - {nu}]
    jmp .Lstay_\m\()_0
.endif
.Lgrow_\m:
    mov rsi, rbp
    V_RUST {v_app}
    V_NEXT \m 1
    # both parts are nodes of the file: so may be the whole
.Lfile_ret_\m:
    # Match the ordinary join before probing the two tables.
    mov ebx, eax
.Lfile_\m:
    NODE_HASH rbp
    movabs rsi, {ftab_at}
    and ecx, [r14 + {s_fmask}]
1:  mov eax, [rsi + rcx*4]
    test eax, eax
    je 2f
    inc ecx
    and ecx, [r14 + {s_fmask}]
    cmp [r8 + rax*8 + 8], rbp
    jne 1b
    cmp byte ptr [r8 + rax*8 + {o_tag}], {app}
    jne 1b
    V_NEXT \m 1
2:  V_PROBE \m
# ================ no application: a binder's parts, one after the other
    .p2align 4
.Lbody_\m\()_oth:
    cmp byte ptr [r8 + rbx*8 + {o_tag}], {pi}
    ja .Lrust_\m
    push rbx
    mov ebx, [r8 + rbx*8 + 8]
    V_GO call \m 3
    mov rbx, [rsp]
    push rax
    cmp r13d, {dmax}
    ja .Ldeep_\m
    inc r13d
.if \m != 2
    add r15, [r14 + {s_d1}]
.endif
    mov ebx, [r8 + rbx*8 + 12]
    V_GO call \m 3
    dec r13d
.if \m != 2
    sub r15, [r14 + {s_d1}]
.endif
.Lbind_\m:
    # is the binder there?
    pop rbp
    pop rcx
    movzx esi, byte ptr [r8 + rcx*8 + {o_tag}]
    shl rax, 32
    or rax, rbp
    test [r14 + {s_engine_bits}], rax
    jz .Lbind_rust
    NODE_HASH rax
    movabs rbp, {etab_at}
3:  and ecx, [r14 + {s_omask}]
    mov ebx, [rbp + rcx*4]
    test ebx, ebx
    je .Lbind_new
    inc ecx
    cmp [r8 + rbx*8 + 8], rax
    jne 3b
    cmp [r8 + rbx*8 + {o_tag}], sil
    jne 3b
    mov eax, ebx
    ret
.Ldeep_\m:
    mov esi, [r8 + rbx*8 + 12]
    lea edx, [r13 + 1]
    mov rcx, r9
    V_LS \m
    V_RUST {v_deep}
    jmp .Lbind_\m
.Lrust_\m:
    mov rsi, rbx
    mov rdx, r13
    mov rcx, r9
    V_LS \m
    V_RUST \other
    ret
.if \m != 2
# ================ the variables read lie further apart than a window: eight at most side by side
.Lfar_\m:
    shrx rax, [r8 + rbx*8], r13
    lea rbp, [r15 + rbx]
    popcnt rcx, rax
    cmp ecx, 8
    ja .Lwide_\m
    vpxor xmm0, xmm0, xmm0
    vmovdqu [rsp - 32], ymm0
    lea rsi, [rsp - 32]
1:  tzcnt rcx, rax
    neg rcx
    mov ecx, [r9 + rcx*4]
    mov [rsi], ecx
    add rsi, 4
    blsr rax, rax
    jne 1b
    vmovdqu ymm0, [rsp - 32]
    V_PLACE
    V_SAME .Lmiss_\m
    # more: masked windows from the lowest variable on, in the free slot
.Lwide_\m:
    inc rbp
    push rbp
    tzcnt rcx, rax
    shrx rax, rax, rcx
    neg rcx
    lea rbp, [r9 + rcx*4 - 28]
    mov rsi, [r14 + {s_wk}]
    vpxor xmm1, xmm1, xmm1
1:  movzx ecx, al
    shl ecx, 5
    vmovdqu ymm0, [rbp]
    vpand ymm0, ymm0, [r14 + rcx - {masks}]
    add rsi, 32
    vmovdqa [rsi], ymm0
    vpaddd ymm1, ymm1, ymm0
    vpmulld ymm1, ymm1, [r14 + {s_mult}]
    sub rbp, 32
    shr rax, 8
    jne 1b
    pop rbp
    vextracti128 xmm2, ymm1, 1
    vpaddd xmm1, xmm1, xmm2
    vmovq rax, xmm1
    vpextrq rcx, xmm1, 1
    xor rax, rcx
    xor rax, rbp
    imul rax, [r14 + {s_hash}]
    shr rax, 32
    and eax, {imask}
    cmp [r14 + rax + 32], rbp
    jne 4f
    # its key: the slot still has the number, and window for window the same
    push rdi
    mov rcx, [r14 + rax]
    mov rdi, [r14 + rax + 8]
    cmp [rcx], rdi
    jne 3f
    sub rcx, [r14 + {s_wk}]
2:  vmovdqa ymm0, [rsi]
    vpxor ymm0, ymm0, [rsi + rcx]
    vptest ymm0, ymm0
    jnz 3f
    sub rsi, 32
    cmp rsi, [r14 + {s_wk}]
    jne 2b
    pop rdi
    mov eax, [r14 + rax + 40]
    ret
3:  pop rdi
    # new: the slot gets the next number and the ring goes on
4:  mov rcx, [r14 + {s_wk}]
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
    jb 5f
    lea rcx, [r14 + {wide}]
5:  mov qword ptr [rcx], 0
    mov [r14 + {s_wk}], rcx
    jmp .Lmiss_\m
.endif
.endm
    V_KIND 0 plain {other0} {beta0} {redex0}
    V_KIND 1 levels {other1} {beta1} {redex1}
    V_KIND 2 context {other2} {beta2} {redex2}
.Lfresh_end:
    lea eax, [r10 - {nu}]
.Lend:
    ret
    # a new binder: key rax, tag esi, free slot rcx of the table at rbp (`binder`, `facts`)
.Lbind_new:
.if {makes}
    cmp r10d, [r14 + {s_efull}]
    jae .Lbind_rust
    mov rdi, [r14 + {s_eng}]
    cmp dword ptr [rdi + {oleft}], 0
    je .Lbind_rust
    mov rbx, rax
    shr rbx, 32
    # a body with more variables than the mask tells apart
    cmp word ptr [r8 + rbx*8 + {o_range}], {mask_bits}
    ja .Lbind_rust
    dec dword ptr [rdi + {oleft}]
    movabs rdi, {atab_at}
    mov [rbp + rcx*4], r10d
    mov ecx, eax
    mov [r8 + r10*8 + 8], rax
    mov rbp, [r8 + rbx*8]
    shr rbp
    or rbp, [r8 + rcx*8]
    mov [r8 + r10*8], rbp
    vmovdqa xmm3, [r14 + {s_selx} + 16]
    vpand xmm1, xmm3, [r8 + rcx*8 + 16]
    vpand xmm2, xmm3, [r8 + rbx*8 + 16]
    vpsubusw xmm2, xmm2, [r14 + {s_under}]
    vpor xmm3, xmm1, xmm2
    vpmaxuw xmm4, xmm1, xmm2
    vpaddusb xmm5, xmm1, xmm2
    vpblendw xmm3, xmm3, xmm4, 0x30
    vpblendw xmm3, xmm3, xmm5, 0x80
    vmovdqa [r8 + r10*8 + 16], xmm3
    mov [r8 + r10*8 + {o_head}], r10d
    mov [r8 + r10*8 + {o_tag}], sil
    mov eax, r10d
    add r10d, {nu}
    # its work: one more than that of its parts, none if nothing in it changes
    mov ecx, [r8 + rax*8 + {o_range}]
    test ecx, {f_lp} << 24 | 0xffff
    je 1f
    add byte ptr [r8 + rax*8 + {o_work}], 1
    jnc 2f
    mov byte ptr [r8 + rax*8 + {o_work}], 255
    ret
1:  mov byte ptr [r8 + rax*8 + {o_work}], 0
2:  ret
.endif
.Lbind_rust:
    mov rdx, rsi
    mov rsi, rax
    V_RUST {v_bind}
    ret
.Ltoo_deep:
    mov rdi, [r14 + {s_eng}]
    and rsp, -16
    call {v_too_deep}
.Lnobody:
    mov rdi, [r14 + {s_eng}]
    and rsp, -16
    call {v_nobody}
# by state, by F_LP, by tag: NIL BVAR SORT CONST APP LAM PI LET PROJ NAT STR BYTES CELL and three nobody has
.macro V_ROWS a b c d e f g
    .quad \a, \b, \c, \c, \d, \e, \f, \f, \f, \g, \g, \g, \g, .Lnobody, .Lnobody, .Lnobody
.endm
.macro V_DOORA m st
    V_ROWS .Lend .Lvar_\m\()_\st .Lstay_\m\()_\st .Lapp_\m\()_\st .Loth_\m\()_\st .Loth_\m\()_\st .Lstay_\m\()_\st
.if \m == 1
    V_ROWS .Lnobody .Lnobody .Lleaf_\st .Lapp_lp_\st .Loth_lp_\st .Loth_lp_\st .Lstay_1_\st
.else
    V_ROWS .Lnobody .Lnobody .Lstay_\m\()_\st .Lapp_\m\()_\st .Loth_\m\()_\st .Loth_\m\()_\st .Lstay_\m\()_\st
.endif
.endm
.macro V_DOORS m
    V_DOORA \m 0
    V_DOORA \m 1
    V_ROWS .Lnobody .Ldvar_\m .Ldstay_\m .Ldapp_\m .Ldlam_\m .Ldoth_\m .Ldstay_\m
.if \m == 1
    V_ROWS .Lnobody .Lnobody .Ldleaf .Ldown_1 .Ldlam_lp .Ldoth_lp .Ldstay_1
.else
    V_ROWS .Lnobody .Lnobody .Ldstay_\m .Ldapp_\m .Ldlam_\m .Ldoth_\m .Ldstay_\m
.endif
    V_ROWS .Lnobody .Lvvar_\m .Lvstay_\m .Lvapp_\m .Lvoth_\m .Lvoth_\m .Lvstay_\m
.if \m == 1
    V_ROWS .Lnobody .Lnobody .Lvleaf .Lask_1_app .Lask_1_oth .Lask_1_oth .Lvstay_1
.else
    V_ROWS .Lnobody .Lnobody .Lvstay_\m .Lvapp_\m .Lvoth_\m .Lvoth_\m .Lvstay_\m
.endif
    V_ROWS .Lnobody .Lnobody .Lnobody .Lbody_\m\()_app .Lbody_\m\()_oth .Lbody_\m\()_oth .Lnobody
    V_ROWS .Lnobody .Lnobody .Lnobody .Lbody_\m\()_app .Lbody_\m\()_oth .Lbody_\m\()_oth .Lnobody
.endm
    .pushsection .data.rel.ro.lke_doors, "aw", @progbits
    .p2align 3
    .globl lke_doors
lke_doors:
    V_DOORS 0
    V_DOORS 1
    V_DOORS 2
    V_ROWS .Lfresh_end .Lvar_1_2 .Lstay_1_2 .Lapp_1_2 .Loth_1_2 .Loth_1_2 .Lstay_1_2
    V_ROWS .Lnobody .Lnobody .Lleaf_2 .Lapp_lp_2 .Loth_lp_2 .Loth_lp_2 .Lstay_1_2
    V_ROWS .Lfresh_end .Lvar_0_2 .Lstay_0_2 .Lapp_0_2 .Loth_0_2 .Loth_0_2 .Lstay_0_2
    V_ROWS .Lfresh_end .Lvar_2_2 .Lstay_2_2 .Lapp_2_2 .Loth_2_2 .Loth_2_2 .Lstay_2_2
    .popsection
"#,
    nodes = const BASE, imt = const IMT, atab_at = const ATAB_AT, etab_at = const ETAB_AT, ftab_at = const FTAB_AT, nu = const NU, masks = const MASKS, nct = const (NCT - IMT), mul = const APP_MUL as i64,
    wide = const (WIDE - IMT), wend = const (WIDE_END - IMT), wslot = const WSLOT, disp = const (DISP - IMT), imask = const IMASK, lnmask = const LNMASK, cmask = const ((1u32 << CMB) - 1) << 4,
    neng = const offset_of!(Kernel, ex.neng), oleft = const offset_of!(Kernel, ex.oleft), mask_bits = const MASK_BITS, makes = const !cfg!(narrow) as u32,
    o_range = const offset_of!(Rec, range), o_tag = const offset_of!(Rec, tag), o_head = const offset_of!(Rec, head), o_work = const offset_of!(Rec, work), f_lp = const F_LP,
    fresh = const FRESH,
    s_engine_bits = const so(offset_of!(Side, engine_bits)),
    s_mult = const so(offset_of!(Side, mult)), s_hash = const so(offset_of!(Side, hash)), s_left = const so(offset_of!(Side, left)), s_more = const so(offset_of!(Side, more)), chain = const CHAIN, s_keep = const so(offset_of!(Side, keep)), s_selx = const so(offset_of!(Side, selx)), s_one = const so(offset_of!(Side, one)), s_under = const so(offset_of!(Side, under)),
    s_end = const so(offset_of!(Side, end)), s_eng = const so(offset_of!(Side, eng)), s_fmask = const so(offset_of!(Side, fmask)), s_amask = const so(offset_of!(Side, amask)), s_omask = const so(offset_of!(Side, omask)), s_efull = const so(offset_of!(Side, efull)),
    s_cm = const so(offset_of!(Side, cm)), s_d1 = const so(offset_of!(Side, d1)), s_wk = const so(offset_of!(Side, wk)), s_ser = const so(offset_of!(Side, ser)),
    s_lists = const so(offset_of!(Side, lists)), list_shift = const 64 - crate::level::LIST_BITS,
    cons = const CONST, app = const APP, lam = const LAM, pi = const PI, dmax = const DMAX,
    v_leaf = sym v_leaf, v_app = sym v_app, v_bind = sym v_bind, v_deep = sym v_deep, v_lost = sym v_lost, v_keep = sym v_keep, v_too_deep = sym v_too_deep, v_nobody = sym v_nobody,
    other0 = sym v_other::<0>, other1 = sym v_other::<1>, other2 = sym v_other::<2>, beta0 = sym v_beta::<0>, beta1 = sym v_beta::<1>, beta2 = sym v_beta::<2>, redex0 = sym v_redex::<0>, redex1 = sym v_redex::<1>, redex2 = sym v_redex::<2>,
);
// an entry of the memo of lists: its key in the first eight bytes, the list behind them; its place is `Memo2::at`
const _: () = assert!(std::mem::size_of::<(u64, u32)>() == 16 && offset_of!((u64, u32), 1) == 8);
/// The memo's place in bytes: the bits of a hash that count.
pub(crate) const IMASK: u32 = ((1u32 << LMB) - 1) << 6;
const _: () = assert!(E0 == 1 << 31);
const _: () = assert!(LMB <= 26 && DISP + DISP_BYTES - IMT < 1 << 31);
const _: () = assert!(
    offset_of!(Rec, tag) == offset_of!(Rec, range) + 2
        && offset_of!(Rec, flags) == offset_of!(Rec, tag) + 1
        && offset_of!(Rec, a) == 8
        && offset_of!(Rec, b) == 12
);
const _: () = assert!(NU == 4 && F_LP == 1 && NIL == 0 && BVAR == 1 && SORT == 2 && CONST == 3 && APP == 4 && LAM == 5 && PI == 6 && LET == 7 && PROJ == 8);
