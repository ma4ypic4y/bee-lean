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
/// Ids are never reused in a run (condition 11), and all three words are of the run as well: nodes of the file that are
/// never dropped. `alike.rs` keeps ids from one declaration to the next and goes by this.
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
pub const DEPTH: usize = 1 << 17;
pub const SLOTS_AT: usize = behind(crate::engine::POOL_AT + crate::engine::POOL * 4, NEAR);
pub const SLOTS: *mut [u32; 2] = SLOTS_AT as *mut [u32; 2];
// `--cfg tiny`: just enough for the small tests (app-lam 4,000 environments, beta-ladder 2,001,002 slots); a file that
// makes more in one declaration ends at the limit, exit 2
pub const SLOTS_MAX: usize = if cfg!(tiny) { 2 * DEPTH + 2_001_100 } else { 1 << 26 };
/// The same place as a number, for machine code.
/// Between the tables here in the build `--cfg apart`: the machine code reaches them all from the first one.
const NEAR: usize = 1 << 27;
pub const ENVS_AT: usize = behind(SLOTS_AT + SLOTS_MAX * 8, NEAR);
pub const ENVS: *mut Env = ENVS_AT as *mut Env;
pub const ENVS_MAX: usize = if cfg!(tiny) { DEPTH + 4_100 } else { 1 << 25 };
/// The step from one environment's number to the next one's.
pub const EU: u32 = 2;
const _: () = assert!(ENVS_MAX * EU as usize <= 1 << 32 && 16 % EU == 0);
pub const CHAIN_AT: usize = behind(ENVS_AT + ENVS_MAX * 16, NEAR) + 64;
/// The word in front of the chain. No cell has this number and no node this stamp: who looks for a variable of the
/// empty context finds something new and never something seen (0 is the stamp of a node nobody has walked). The second
/// wall behind `heap::RANGE_MAX`.
const NO_CELL: u32 = u32::MAX - 1;
/// The chain once more, the other way round, for the walk: the cell of variable i lies i words behind that of variable
/// 0, so the place of the lowest variable in a mask is an index as it stands. Written with the chain, by `push`, by
/// `Kernel::binders` and in walk_app.rs, and by nobody else. The word behind the first cell is `NO_CELL`, as it is in front of the chain.
pub const DOWN_AT: usize = behind(CHAIN_AT + DEPTH * 4, NEAR);
/// The types of the context's variables: beside each word of `DOWN_AT` the `dom` of its cell, written by `push`.
pub const DOMS_AT: usize = behind(DOWN_AT + DEPTH * 4 + 64, NEAR);
/// By place in the context: the cell whose node stands at this place of the engine's pool (`Eng::cid`). 64 bytes before
/// it belong to the table, as before the chain: eight are read at a time.
pub const CID_AT: usize = behind(DOMS_AT + DEPTH * 4, NEAR) + 64;
/// The engine's memo of nodes built in the context (`Eng::cm`), 16 bytes an entry.
pub const CM_AT: usize = behind(CID_AT + (DEPTH + 1) * 4, NEAR);
pub const CELLS_AT: usize = behind(CM_AT + (16 << crate::engine::CMB), NEAR);
/// Cells of one run; more is exit 2.
pub const CELLS_MAX: usize = if cfg!(tiny) { 1 << 17 } else { 1 << 27 };
/// By cell: the cell pushed over it last, 0: none. It only saves a look into the index.
pub const KIDS_AT: usize = behind(CELLS_AT + CELLS_MAX * 16, NEAR);
const KIDS: *mut u32 = KIDS_AT as *mut u32;
/// By cell: the cell pushed over it before the one `KIDS` names, 0: none. The second last child, so that children
/// that take turns are found without the index. `KIDS` is read by machine code and stays as it is; this table is read
/// and written here alone. Cell ids are never given out again, so it is never cleared, like `KIDS`.
pub const TWINS_AT: usize = behind(KIDS_AT + CELLS_MAX * 4, NEAR);
const TWINS: *mut u32 = TWINS_AT as *mut u32;
// `Clos::index` holds a cell's place in bytes, in 32 bits
const _: () = assert!(CELLS_MAX * 16 <= 1 << 32 && std::mem::size_of::<Cell>() == 16);

fn first_envs() {
    unsafe {
        for l in 0..=DEPTH {
            *env_at(ctx_env(l)) = Env { off: 0, len: l as u32, ls: 0, pad: 0 }
        }
        *(CHAIN_AT as *mut u32).sub(1) = NO_CELL;
        *(DOWN_AT as *mut u32).add(DEPTH) = NO_CELL;
    }
}
/// The first `len` cells of the context as an environment.
#[inline(always)]
pub const fn ctx_env(len: usize) -> u32 {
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
/// The `len` slots at `from` once more at `to`, the first slot of the environment made last (`new_env`): four at a time,
/// so up to four behind them are written, too. They are the new one's own, which its caller fills afterwards, or nobody's:
/// behind the last environment `new_env` leaves DEPTH slots of the table free. The test builds put there what is no slot.
#[inline(always)]
pub fn copy_slots(from: u32, to: u32, len: u32) {
    use std::arch::x86_64::*;
    #[cfg(any(audit, tiny))]
    {
        if from + len > to {
            limit("AUDIT: slots are copied over themselves")
        }
        (to + len..to + len + 64).for_each(|i| *slot(i) = [u32::MAX - 3; 2])
    }
    let (from, to, mut i) = (SLOTS.wrapping_add(from as usize), SLOTS.wrapping_add(to as usize), 0);
    loop {
        unsafe { _mm256_storeu_si256(to.add(i) as *mut __m256i, _mm256_loadu_si256(from.add(i) as *const __m256i)) }
        i += 4;
        if i >= len as usize {
            break;
        }
    }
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
    /// The length of the chain, written by `binders` once a binder, before the first call that reads it.
    #[inline(always)]
    pub fn set_len(&mut self, len: usize) {
        self.0 = len;
    }
    /// The place of the last cell in `DOWN_AT`: the cell of variable i lies i words behind it.
    #[inline(always)]
    pub fn top(&self) -> *const u32 {
        (DOWN_AT as *const u32).wrapping_add(DEPTH).wrapping_sub(self.0)
    }
    /// The cell of variable i of the context.
    #[inline(always)]
    pub fn var(&self, i: u32) -> u32 {
        if i as usize >= self.0 {
            limit("a variable outside the context")
        }
        unsafe { *(CHAIN_AT as *const u32).add(self.0 - 1 - i as usize) }
    }
    /// Its type, as it stands beside the chain.
    #[cfg(audit)]
    pub fn dom(&self, i: u32) -> u32 {
        unsafe { *(DOMS_AT as *const u32).add(DEPTH - self.0 + i as usize) }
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

/// The hash of a cell's key: the 8 bytes (dom, val) and `next`, by two crc32 instructions.
#[inline(always)]
fn cell_hash(key: u64, next: u32) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u32, _mm_crc32_u64};
    unsafe { _mm_crc32_u32(_mm_crc32_u64(0, key) as u32, next) }
}

/// The limit of `CELLS_MAX` reached: a cold function of its own, so that `intern`'s usual way keeps only
/// the frame that this one call needs.
#[cold]
#[inline(never)]
fn too_many() -> ! {
    limit("too many binders")
}

#[repr(C)]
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
        first_envs();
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
        // the audit build walks made-up terms, too, whose nodes are the engine's
        #[cfg(all(any(tiny, narrow, alike_judge), not(audit)))]
        if !is_file(dom) || !is_file(val) {
            limit("AUDIT: a cell whose type or value is no node of the file")
        }
        let d = self.chain.0;
        let chain = CHAIN_AT as *mut u32;
        let next = if d == 0 { 0 } else { unsafe { *chain.add(d - 1) } };
        let id = self.cell(dom, val, next);
        if d + 1 >= DEPTH {
            limit("too many open binders")
        }
        unsafe {
            *chain.add(d) = id;
            *(DOWN_AT as *mut u32).add(DEPTH - 1 - d) = id;
            *(DOMS_AT as *mut u32).add(DEPTH - 1 - d) = dom
        }
        self.chain.0 = d + 1;
        *slot(d as u32) = if val != 0 { [val, ctx_env(d)] } else { [0, d as u32] };
        id
    }
    /// The cell (dom, 0, next): for machine code that has looked in `KIDS` and missed.
    #[inline(always)]
    pub(crate) fn intern_c(&mut self, dom: u32, next: u32) -> u32 {
        self.cell(dom, 0, next)
    }
    /// The one cell with this content, made if there is none. The only way in: `new_kid` and `intern` rely on what was
    /// asked here before them.
    #[inline(always)]
    fn cell(&mut self, dom: u32, val: u32, next: u32) -> u32 {
        // (dom, val) as one word: a cell's first two fields, compared in one instruction. No test for 0: cell 0 is
        // zero, and `dom` is a node id, a positive multiple of NU, so its first word is never 0.
        let key = (dom as u64) | ((val as u64) << 32);
        let word = |i: u32| unsafe { *(CELLS_AT as *const u64).add(i as usize * 2) };
        let k = unsafe { *KIDS.add(next as usize) };
        if word(k) == key {
            return k;
        }
        if k == 0 {
            return self.new_kid(dom, val, next);
        }
        let tw = unsafe { *TWINS.add(next as usize) };
        if word(tw) == key {
            // the second last child is the last one now, and the old last is second
            unsafe {
                *KIDS.add(next as usize) = tw;
                *TWINS.add(next as usize) = k;
            }
            return tw;
        }
        self.intern(dom, val, next, k, tw)
    }
    /// A new cell whose parent `next` has no child yet: `KIDS[next] == 0` says no cell with this `next` exists, so
    /// there is nothing to search and nothing to hash. The cell is not entered into `index`: it is `KIDS[next]` until
    /// its parent gets a second, different child (`intern`), and `grow_cells` re-enters only what is in `index`.
    #[inline(always)]
    fn new_kid(&mut self, dom: u32, val: u32, next: u32) -> u32 {
        let id = self.cells.0;
        if id >= CELLS_MAX {
            too_many()
        }
        self.cells.0 = id + 1;
        let off = (id as u32) << 4;
        unsafe {
            let p = (CELLS_AT as *mut u8).add(off as usize);
            (p as *mut u64).write_unaligned((dom as u64) | ((val as u64) << 32));
            (p as *mut u32).add(2).write_unaligned(next);
            (p as *mut u32).add(3).write_unaligned(0);
            *KIDS.add(next as usize) = id as u32;
        }
        if id * 2 >= self.index.len() {
            return self.grow_cells(next, id as u32);
        }
        id as u32
    }
    /// The one cell with this content, when `KIDS[next]` is `k` and `TWINS[next]` is `tw`, whose keys both differ from
    /// this one. When `tw` is 0, `k` is the only child of `next` and is not in `index` yet: it is entered, and the new
    /// cell added without a search (no other cell with this `next` exists). Otherwise both `k` and `tw` are in `index`
    /// and the table is searched as before.
    ///
    /// The key is the 12 bytes (dom, val, next), compared as one u64 and one u32 and hashed by two crc32
    /// instructions. The slices are read unchecked where the invariant gives the bound: `at` is masked by the
    /// table's power-of-two length (at least 2: `new` makes it 1<<16 or 1<<1, `grow_cells` doubles it); every
    /// entry in the table is a cell's byte offset, below `cells.0 * 16` (only cells 1..cells.0 are ever
    /// entered, here and in `grow_cells`); a new cell's id is `cells.0` before the increment, below
    /// `CELLS_MAX` by the limit test.
    #[inline(never)]
    fn intern(&mut self, dom: u32, val: u32, next: u32, k: u32, tw: u32) -> u32 {
        let key = (dom as u64) | ((val as u64) << 32);
        let len = self.index.len();
        let mask = len.wrapping_sub(1);
        let index = self.index.as_mut_ptr();
        let cells = CELLS_AT as *mut u8;
        let mut at = cell_hash(key, next) as usize & mask;
        if tw == 0 {
            // `k` is the only child of `next` and is not in `index` yet: enter it, and add the new cell. No search:
            // the only cell with this `next` is `k`, and its key differs.
            let id = self.cells.0;
            if id >= CELLS_MAX {
                too_many()
            }
            self.cells.0 = id + 1;
            let off = (id as u32) << 4;
            unsafe {
                let p = cells.add(off as usize);
                (p as *mut u64).write_unaligned(key);
                (p as *mut u32).add(2).write_unaligned(next);
                (p as *mut u32).add(3).write_unaligned(0);
                while *index.add(at) != 0 {
                    at = (at + 1) & mask;
                }
                *index.add(at) = off;
                let kp = cells.add((k as usize) << 4);
                let kkey = (kp as *const u64).read_unaligned();
                let mut kat = cell_hash(kkey, next) as usize & mask;
                while *index.add(kat) != 0 {
                    kat = (kat + 1) & mask;
                }
                *index.add(kat) = k << 4;
                *TWINS.add(next as usize) = k;
                *KIDS.add(next as usize) = id as u32;
            }
            if id * 2 >= len {
                return self.grow_cells(next, id as u32);
            }
            return id as u32;
        }
        loop {
            let off = unsafe { *index.add(at) };
            if off == 0 {
                break;
            }
            let p = unsafe { cells.add(off as usize) };
            if unsafe {
                (p as *const u64).read_unaligned() == key
                    && (p as *const u32).add(2).read_unaligned() == next
            } {
                let id = off >> 4;
                unsafe {
                    *TWINS.add(next as usize) = k;
                    *KIDS.add(next as usize) = id;
                }
                return id;
            }
            at = (at + 1) & mask;
        }
        let id = self.cells.0;
        if id >= CELLS_MAX {
            too_many()
        }
        self.cells.0 = id + 1;
        let off = (id as u32) << 4;
        unsafe {
            let p = cells.add(off as usize);
            (p as *mut u64).write_unaligned(key);
            (p as *mut u32).add(2).write_unaligned(next);
            (p as *mut u32).add(3).write_unaligned(0);
            *index.add(at) = off;
            *TWINS.add(next as usize) = k;
            *KIDS.add(next as usize) = id as u32;
        }
        if id * 2 >= len {
            return self.grow_cells(next, id as u32);
        }
        id as u32
    }
    /// Twice the size, every cell in `index` entered again: no comparison, since all cells differ. Cells that are not
    /// in `index` (the only child of a parent) stay out. It ends the call of `intern` (it writes `KIDS` and gives the
    /// id back), so that the usual way has no call to keep a frame for.
    #[cold]
    #[inline(never)]
    fn grow_cells(&mut self, next: u32, id: u32) -> u32 {
        let len = self.index.len();
        let old = self.index.as_ptr();
        let mut t: Vec<u32> = vec![];
        crate::heap::longer(&mut t, len * 2);
        let mask = len * 2 - 1;
        let tp = t.as_mut_ptr();
        let cells = CELLS_AT as *const u8;
        for i in 0..len {
            let off = unsafe { *old.add(i) };
            if off != 0 {
                let p = unsafe { cells.add(off as usize) };
                let key = unsafe { (p as *const u64).read_unaligned() };
                let nxt = unsafe { (p as *const u32).add(2).read_unaligned() };
                let mut at = cell_hash(key, nxt) as usize & mask;
                while unsafe { *tp.add(at) } != 0 {
                    at = (at + 1) & mask;
                }
                unsafe { *tp.add(at) = off };
            }
        }
        self.index = t;
        unsafe { *KIDS.add(next as usize) = id }
        // Harmless: it changes nothing but the shape of the call (the compiler cannot see that the answer is
        // `id`, so the call from `intern` stays a tail `jmp` instead of a call whose result is known).
        std::hint::black_box(id)
    }
    #[inline(always)]
    pub fn pop(&mut self) {
        debug_assert!(self.chain.0 > 0);
        self.chain.0 -= 1;
    }
    /// The engine's nodes are gone: a cell forgets which one stands for it. The destructuring has no `..`: a new field must
    /// be listed here or the build fails.
    pub fn clear_engine(&mut self) {
        // slots and environments above `stop` and `etop` are written before they are read; a context has no node of its own
        let Clos { cells, stop: _, etop: _, full: _, chain: _, index: _ } = self;
        for c in cells.iter_mut() {
            c.node = 0
        }
    }
}
