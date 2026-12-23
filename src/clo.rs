//! Closures, environments and the context: the words `ctx`, `engine` and `pair` share.
//!
//! A closure `Cl { n, e, k }` is node n read in environment e. Loose variables below k are binders the running
//! comparison has passed ("local", numbered by the engine); variable i >= k is variable i - k of e. Environment 0 is
//! empty: then n has no variables from k on. Environments are numbered in steps of `EU`: the record of e lies at `ENVS`
//! + 8 e, one address of the machine. An environment is a run of slots; its variable i is slot `len - 1 - i`. `ls` is
//! the substitution its level parameters are read through (`Levels::sub`, 0: as they are). A slot is a closure with k =
//! 0 again, or (0, i): "the variable of the context at position i".
//!
//! The context is a stack of interned cells. Its first L cells are environment `ctx_env(L)`, for every L, always there,
//! nothing is copied. The slot of a `let` variable is its value read in the context before it, so a lookup sees through
//! it.
use crate::heap::*;
use crate::info::INFO_END;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Cl {
    pub n: u32,
    pub e: u32,
    pub k: u32,
}
#[derive(Clone, Copy, Default, Debug)]
#[repr(C)]
pub struct Env {
    pub off: u32,
    pub len: u32,
    pub ls: u32,
    pub pad: u32,
}
/// A binder of the context, interned by (dom, val, next): the same id is the same variable in the same surroundings.
/// Ids are never reused in a run (condition 11).
#[derive(Clone, Copy, Default, Debug)]
#[repr(C)]
pub struct Cell {
    pub dom: u32,  // its type: a file node, read in the context `next`
    pub val: u32,  // value of a `let`, or 0
    pub next: u32, // the cell below, 0: none
    /// the engine's node for it (a CELL, or the value of a `let`), made when somebody asks; 0 after `clear_engine`
    pub node: u32,
}
/// Deepest context; deeper is exit 2.
pub const DEPTH: usize = 96 * 1024;
pub const SLOTS: *mut [u32; 2] = INFO_END as *mut [u32; 2];
// `--cfg tiny`: just enough for the small tests (app-lam 4,000 environments, beta-ladder 2,001,002 slots); a file that
// makes more in one declaration ends at the limit, exit 2
const SLOTS_MAX: usize = if cfg!(tiny) { 2 * DEPTH + 2_001_100 } else { 1 << 26 };
pub const ENVS: *mut Env = (INFO_END + SLOTS_MAX * 8) as *mut Env;
const ENVS_MAX: usize = if cfg!(tiny) { DEPTH + 4_100 } else { 1 << 25 };
/// The step from one environment's number to the next one's.
pub const EU: u32 = 2;
const _: () = assert!(ENVS_MAX * EU as usize <= 1 << 32 && 16 % EU == 0);
const CHAIN_AT: usize = INFO_END + SLOTS_MAX * 8 + ENVS_MAX * 16 + 64;
/// The word in front of the chain. No cell has this number and no node this stamp: who looks for a variable of the
/// empty context finds something new and never something seen (0 is the stamp of a node nobody has walked). The second
/// wall behind `heap::RANGE_MAX`.
const NO_CELL: u32 = u32::MAX - 1;
const CELLS_AT: usize = CHAIN_AT + DEPTH * 4;
/// Cells of one run; more is exit 2.
pub const CELLS_MAX: usize = 1 << 27;
/// By cell: the cell pushed over it last, 0: none. It only saves a look into the index.
const KIDS: *mut u32 = (CELLS_AT + CELLS_MAX * 16) as *mut u32;
pub const CLO_END: usize = CELLS_AT + CELLS_MAX * 20;
/// `nd(i)` can be read for every u32 i: up to here all memory is mapped, and what no table uses reads as zero. New
/// tables at fixed addresses begin here or later.
pub const FREE: usize = BASE + (32 << 32);
const _: () = assert!(CLO_END < FREE);

pub fn map_clo() {
    map_fixed(INFO_END, FREE - INFO_END);
    unsafe {
        for l in 0..=DEPTH {
            *env_at(ctx_env(l)) = Env { off: 0, len: l as u32, ls: 0, pad: 0 }
        }
        *(CHAIN_AT as *mut u32).sub(1) = NO_CELL;
    }
}
/// The first `len` cells of the context as an environment.
#[inline(always)]
pub fn ctx_env(len: usize) -> u32 {
    EU + len as u32 * EU
}
#[inline(always)]
pub fn is_ctx(e: u32) -> bool {
    e.wrapping_sub(EU) <= DEPTH as u32 * EU
}
/// Of the first cells of the context (`is_ctx`), how many.
#[inline(always)]
pub fn ctx_len(e: u32) -> u32 {
    (e / EU).wrapping_sub(1)
}
#[inline(always)]
pub const fn env_at(e: u32) -> *mut Env {
    ENVS.wrapping_byte_add(e as usize * (std::mem::size_of::<Env>() / EU as usize))
}
#[inline(always)]
pub fn env(e: u32) -> &'static Env {
    #[cfg(any(audit, tiny))]
    if e % EU != 0 {
        limit("AUDIT: no environment has this number")
    }
    unsafe { &*env_at(e) }
}
#[inline(always)]
pub fn slot(i: u32) -> &'static mut [u32; 2] {
    unsafe { &mut *SLOTS.add(i as usize) }
}
/// Variable i of environment e.
#[inline(always)]
pub fn entry(e: u32, i: u32) -> [u32; 2] {
    let v = env(e);
    debug_assert!(i < v.len);
    *slot(v.off + v.len - 1 - i)
}

/// The context: cell ids, outermost first; read it as a slice.
pub struct Chain(usize);
impl std::ops::Deref for Chain {
    type Target = [u32];
    #[inline(always)]
    fn deref(&self) -> &[u32] {
        unsafe { std::slice::from_raw_parts(CHAIN_AT as *const u32, self.0) }
    }
}
impl Chain {
    #[inline(always)]
    pub fn truncate(&mut self, len: usize) {
        debug_assert!(len <= self.0);
        self.0 = len;
    }
    /// The place of the last cell.
    #[inline(always)]
    pub fn top(&self) -> *const u32 {
        (CHAIN_AT as *const u32).wrapping_add(self.0).wrapping_sub(1)
    }
    /// The cell of variable i of the context.
    #[inline(always)]
    pub fn var(&self, i: u32) -> u32 {
        if i as usize >= self.0 {
            limit("a variable outside the context")
        }
        unsafe { *(CHAIN_AT as *const u32).add(self.0 - 1 - i as usize) }
    }
}
/// The cells by id, as a slice; cell 0 is none.
pub struct Cells(usize);
impl std::ops::Deref for Cells {
    type Target = [Cell];
    #[inline(always)]
    fn deref(&self) -> &[Cell] {
        unsafe { std::slice::from_raw_parts(CELLS_AT as *const Cell, self.0) }
    }
}
impl std::ops::DerefMut for Cells {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [Cell] {
        unsafe { std::slice::from_raw_parts_mut(CELLS_AT as *mut Cell, self.0) }
    }
}

pub struct Clos {
    pub stop: u32, // next free slot
    pub etop: u32, // next free environment
    /// never set any more: `new_env` ends the run itself
    pub full: bool,
    pub chain: Chain,
    pub cells: Cells,
    index: Vec<u32>, // hash table of the cells, a power of two, at most half full
}
impl Clos {
    pub fn new() -> Clos {
        map_clo();
        let bits = if cfg!(tiny) { 1 } else { 16 };
        Clos {
            stop: DEPTH as u32,
            etop: ctx_env(DEPTH + 1),
            full: false,
            chain: Chain(0),
            cells: Cells(1),
            index: vec![0; 1 << bits],
        }
    }
    /// Forget the environments made by the last check; the context stays.
    #[inline(always)]
    pub fn begin(&mut self) {
        self.stop = DEPTH as u32;
        self.etop = ctx_env(DEPTH + 1);
    }
    /// An environment of `len` slots, which the caller fills: its number and its first slot. No room: exit 2 on the
    /// spot, so that no slot is ever given out while somebody holds it.
    #[inline(always)]
    pub fn new_env(&mut self, len: u32, ls: u32) -> (u32, u32) {
        if self.stop as usize + len as usize + DEPTH > SLOTS_MAX || self.etop >= ENVS_MAX as u32 * EU {
            limit("too many closures");
        }
        let (off, e) = (self.stop, self.etop);
        unsafe { *env_at(e) = Env { off, len, ls, pad: 0 } }
        self.stop += len;
        self.etop += EU;
        (e, off)
    }
    /// The whole context as an environment.
    #[inline(always)]
    pub fn here(&self) -> u32 {
        ctx_env(self.chain.len())
    }
    /// Open a binder with domain `dom` (a file node read in the present context), `val` its value or 0.
    #[inline]
    pub fn push(&mut self, dom: u32, val: u32) -> u32 {
        let d = self.chain.0;
        let chain = CHAIN_AT as *mut u32;
        let next = if d == 0 { 0 } else { unsafe { *chain.add(d - 1) } };
        let mut id = unsafe { *KIDS.add(next as usize) };
        let c = unsafe { &*(CELLS_AT as *const Cell).add(id as usize) };
        if id == 0 || c.dom != dom || c.val != val {
            id = self.intern(dom, val, next)
        }
        if d + 1 >= DEPTH {
            limit("too many open binders")
        }
        unsafe { *chain.add(d) = id }
        self.chain.0 = d + 1;
        *slot(d as u32) = if val != 0 { [val, ctx_env(d)] } else { [0, d as u32] };
        id
    }
    /// The one cell with this content.
    #[inline(never)]
    fn intern(&mut self, dom: u32, val: u32, next: u32) -> u32 {
        let hash = |c: &Cell| {
            let h = ((c.dom as u64) << 32 | c.next as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            (h ^ h >> 32 ^ c.val as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93) >> 20
        };
        let new = Cell { dom, val, next, node: 0 };
        let mut at = hash(&new) as usize;
        let id = loop {
            at &= self.index.len() - 1;
            let id = self.index[at];
            if id == 0 {
                break 0;
            }
            let c = &self.cells[id as usize];
            if c.dom == dom && c.next == next && c.val == val {
                break id;
            }
            at += 1;
        };
        let id = if id != 0 {
            id
        } else {
            let id = self.cells.0;
            if id >= CELLS_MAX {
                limit("too many binders")
            }
            self.cells.0 += 1;
            self.cells[id] = new;
            self.index[at] = id as u32;
            if id * 2 >= self.index.len() {
                // twice the size, everything entered again
                let mut t = vec![0; self.index.len() * 2];
                for i in 1..self.cells.0 {
                    let mut at = hash(&self.cells[i]) as usize & (t.len() - 1);
                    while t[at] != 0 {
                        at = (at + 1) & (t.len() - 1)
                    }
                    t[at] = i as u32;
                }
                self.index = t;
            }
            id as u32
        };
        unsafe { *KIDS.add(next as usize) = id }
        id
    }
    #[inline(always)]
    pub fn pop(&mut self) {
        debug_assert!(self.chain.0 > 0);
        self.chain.0 -= 1;
    }
    pub fn clear_engine(&mut self) {
        for c in self.cells.iter_mut() {
            c.node = 0
        }
    }
}
