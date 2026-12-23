//! The heap: one array of 32-byte node records. Ids 1 .. nfile are the export's nodes in the order of the file (file id
//! + 1); ids from E0 on are nodes the checker makes. Id 0 is "none". Equal ids are the same term; different ids say
//! nothing.
//!
//! **A node's id goes in steps of `NU`**: ids NU, 2 NU, .. for the 1st, 2nd, .. node of the file, E0, E0 + NU, .. for
//! the engine's. So an id is most of an address, and its low bits are free for marks. Whoever counts nodes, or has a
//! table with one entry a node, goes through the functions behind `NU`.
//!
//! All big arrays lie at fixed addresses, reserved once and backed page by page when touched, so a record is read with
//! one load from a constant base (`nd`), and nothing is ever moved.
use crate::kernel::*;
use crate::nat::Nat;
use std::rc::Rc;

// ---------------------------------------------------------------------------------------------- the record
pub const NIL: u8 = 0; // id 0 only
pub const BVAR: u8 = 1; // a = index
pub const SORT: u8 = 2; // a = level
pub const CONST: u8 = 3; // a = name, b = level list
pub const APP: u8 = 4; // a = function, b = argument
pub const LAM: u8 = 5; // a = binder type, b = body
pub const PI: u8 = 6;
pub const LET: u8 = 7; // a = type, b = value, c = body
pub const PROJ: u8 = 8; // a = structure name, b = field, c = term
pub const NAT: u8 = 9; // c = 0: the number a | b << 32; c = 1: number `a` of `bigs`, always 2^64 or more
pub const STR: u8 = 10; // a = index into `strs`: valid UTF-8
pub const BYTES: u8 = 11; // a = index into `bytes`
pub const CELL: u8 = 12; // a free variable: a = type, b = serial, c = value of a `let` variable or 0

pub const F_LP: u8 = 1; // a level parameter occurs

// a loose variable of 64 or more was ever below: `mask` holds all variables and perhaps more, `range` is exact
pub const F_WIDE: u8 = 2;
pub const F_CELL: u8 = 4; // a CELL without a value occurs
/// Everything the rules ask of this node and of all below it is checked, for every context and all level parameters;
/// what is left to the declaration is that the level parameters are its own (`LPSETS`) and that nothing is loose. Set
/// by `pair_block` alone.
pub const F_CLEAN: u8 = 8;
/// On an APP: the argument has the type the function wants, in every context and for all level parameters, provided
/// function and argument are well typed. F_CLEAN is this and everything below. Set by `pair_block` alone.
pub const F_ARG: u8 = 16;
/// On every node of the file except LET, PROJ and NAT: `c` is a td or 0 (see `Rec::c`). It says nothing about whether
/// the node is well typed.
pub const F_TD: u8 = 64;
/// On every node of the file and on no other: a record without it is not there (yet), or the engine made it.
pub const F_OK: u8 = 128;
/// The flags a node gets from its children. The others belong to one node.
const F_JOIN: u8 = F_LP | F_WIDE | F_CELL;
/// Saturation marker. Never subtract from it directly. The full index
/// lives in the BVAR payload, so a walk can recover the exact span.
pub const RANGE_MAX: u16 = if cfg!(tiny) { 2100 } else { u16::MAX };
// Fields that run full and have an exact way out. `--cfg narrow` makes them full almost at once: every answer must stay
// as it is (rule 14). That build reads with the plain reader alone, whose templates write these fields themselves.
/// Variables `Rec::mask` tells apart; its last bit is "this one or a higher one" (F_WIDE).
pub const MASK_BITS: u32 = if cfg!(narrow) { 8 } else { 64 };
/// `Rec::nargs`: so many or more, `nargs` counts them.
pub const NARGS_MAX: u8 = if cfg!(narrow) { 4 } else { u8::MAX };
/// A spine with fewer arguments than this has an exact `nargs`, and a bit for each fits a word of 64.
pub const NARGS_64: u8 = if NARGS_MAX < 64 { NARGS_MAX } else { 64 };

#[derive(Clone, Copy, Default)]
#[repr(C, align(32))]
pub struct Rec {
    /// loose variables 0 .. 63, exact unless F_WIDE. With F_WIDE it says too much, never too little: bit 63 is "63 or
    /// more"
    pub mask: u64,
    pub a: u32,
    pub b: u32,
    /// LET, PROJ, NAT, CELL: see above. APP, CONST of the file: the node of the head constant's type reached after
    /// `nargs` Pis, 0 when that needs a context, an unfolding, or the constant was not declared yet when the node was
    /// read ("td").
    pub c: u32,
    pub head: u32, // the node at the head of the spine; the node itself when it is no application

    // highest serial of a CELL below + 1, types and values of cells included; a number from here on is fresh for the
    // term and for
    pub cell: u16,
    // everything its variables lead to. 0: no variable
    pub range: u16, // highest loose variable + 1; 0: closed
    pub tag: u8,
    pub flags: u8, // F_*: joined over the children
    pub nargs: u8, // arguments of the spine; 255 means "count them"
    /// What an instantiation has to rebuild, as a tree, saturating: the leaves that are open or hold a level parameter,
    /// and the open nodes between them that are no APP. 0: closed and without level parameters
    pub work: u8,
}
/// What the engine remembers of a node, for as long as the engine's nodes live (`clear_engine`). 0 = not known.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Memo {
    pub core: u32, // weak head form without unfolding
    pub whnf: u32,
    pub ty: u32, // the type, provided the node is well typed: never the fact that it was checked
    pub uf: u32, // parent in the union-find of equal terms
}

// ---------------------------------------------------------------------------------------------- the arrays
/// The step from one node's id to the next one's.
pub const NU: u32 = 4;
/// First id of the engine's nodes. A file of more nodes is declined.
pub const E0: u32 = NU << 29;
/// So many nodes at most: every id is below NU * IDS.
const IDS: usize = 1 << 30;
/// Which node it is, counted from 1 (the engine's from `number_of(E0)`).
#[inline(always)]
pub const fn number_of(id: u32) -> u32 {
    id / NU
}
/// The id of the node with this number.
#[inline(always)]
pub const fn id_of(number: u32) -> u32 {
    number * NU
}
/// The ids from `first` up to `end`.
#[inline(always)]
pub fn ids(first: u32, end: u32) -> impl DoubleEndedIterator<Item = u32> {
    (number_of(first)..number_of(end)).map(id_of)
}
/// The entry of a node in a table with one T a node, its first entry (of id 0) at `table`.
#[inline(always)]
pub const fn entry_of<T>(table: *mut T, id: u32) -> *mut T {
    assert!(std::mem::size_of::<T>() % NU as usize == 0);
    table.wrapping_byte_add(id as usize * (std::mem::size_of::<T>() / NU as usize))
}
/// The record of a node as a place in memory.
#[inline(always)]
pub const fn rec(id: u32) -> *mut Rec {
    entry_of(NODES, id)
}
#[inline(always)]
pub const fn stamp(id: u32) -> *mut u32 {
    entry_of(STAMPS, id)
}
#[inline(always)]
pub const fn lps(id: u32) -> *mut u32 {
    entry_of(LPSETS, id)
}
pub const BASE: usize = 0x1000_0000_0000;
pub const NODES: *mut Rec = BASE as *mut Rec;
pub const MEMOS: *mut Memo = (BASE + (IDS << 5)) as *mut Memo;
/// By file node: the context under which the node was walked (module `walk`). Of a CONST, which the walk never stamps:
/// a slot of `pair`.
pub const STAMPS: *mut u32 = (BASE + (IDS << 5) + (IDS << 4)) as *mut u32;
/// Nodes of the file at most.
pub const F_MAX: usize = number_of(E0) as usize;
/// The first id a line of the file does not get any more: `put_file` ends the run with exit 2, and the reader's loop
/// hands over before it comes near. `E0`, and in the tiny build an id that a file of 40 MB reaches, so that a test sees
/// the end: the last node is checked, one more is exit 2.
pub const F_END: u32 = if cfg!(tiny) { id_of(1 << 20) } else { E0 };
/// By file node: id of the exact set of level parameters below (module `level`); written only when F_LP is set.
pub const LPSETS: *mut u32 = (BASE + (IDS << 5) + (IDS << 4) + F_MAX * 4) as *mut u32;
/// The hash table of the file's nodes and the one of the engine's nodes.
pub const FTAB_AT: usize = BASE + (IDS << 5) + (IDS << 4) + F_MAX * 8;
pub const FTAB: *mut u32 = FTAB_AT as *mut u32;
pub const ETAB_AT: usize = BASE + (IDS << 5) + (IDS << 4) + F_MAX * 16;
const ETAB: *mut u32 = ETAB_AT as *mut u32;
/// First address after everything here.
pub const HEAP_END: usize = BASE + (IDS << 5) + (IDS << 4) + F_MAX * 24;
const ETAB_BITS: u32 = 29; // slots of the engine's table at its largest: E_MAX nodes fill half of it
/// Its size after a reset, and the size it goes to when that is half full: big enough for E_KEEP nodes, so that a node
/// is entered twice at most.
const ETAB_MIN: usize = if cfg!(tiny) { 1 << 10 } else { 1 << 23 };
const ETAB_BIG: usize = if cfg!(tiny) { 1 << 12 } else { 1 << 26 };
/// The engine's nodes are dropped at the next declaration when there are more than this (memory: about 60 bytes each).
pub const E_KEEP: u32 = if cfg!(tiny) { 0 } else { 33_000_000 };
/// More nodes of the engine: exit 2. Every node is then below `IDS`, and what packs an id with other bits leaves it
/// room for that (rule 13).
const E_MAX: u32 = 1 << 28;
const _: () = assert!(
    F_MAX + (E_MAX as usize) < IDS
        && IDS * NU as usize <= 1 << 32
        && E_MAX as usize * 2 <= 1 << ETAB_BITS
        && (4usize << ETAB_BITS) <= F_MAX * 8
);

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
}
/// Zeroed memory at a fixed address, backed when touched. Not to be had: exit 2.
pub fn map_fixed(at: usize, len: usize) {
    // PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE
    let p = unsafe { mmap(at as *mut u8, len, 3, 0x2 | 0x20 | 0x4000 | 0x10_0000, -1, 0) };
    if p as usize != at {
        limit("cannot reserve memory");
    }
}
/// Memory that is used again is cleared here, with stores of our own. Pages given back to the system would read as zero
/// too, but then the system does this work; the C library's `memset` clears a long range with one instruction that a
/// count takes for one. So whatever is longer than 2 KB comes here. `clear` stores to all of `at .. at + len`,
/// `clear_all` to a table, `wipe` looks first and stores where something stands, for a range of which a good part was
/// never touched (a page that is only read takes no memory): there `at` is a multiple of 128, and it goes on to the
/// next multiple of 128 behind the end. All of these are tables of 32-bit words.
pub fn clear(at: usize, len: usize) {
    let (n, rest) = (len / 128, len % 128);
    unsafe {
        if n != 0 {
            std::arch::asm!("vpxor {z}, {z}, {z}", "2:", "vmovdqu [{p}], {z:y}", "vmovdqu [{p} + 32], {z:y}", "vmovdqu [{p} + 64], {z:y}", "vmovdqu [{p} + 96], {z:y}", "add {p}, 128", "dec {n}", "jnz 2b",
            z = out(xmm_reg) _, p = inout(reg) at => _, n = inout(reg) n => _, options(nostack))
        }
        for i in (len - rest..len).step_by(4) {
            std::ptr::write_volatile((at + i) as *mut u32, 0)
        }
    }
}
/// Zero is a valid value of every T used here: numbers and records of numbers.
pub fn clear_all<T: Copy>(table: &mut [T]) {
    const { assert!(std::mem::size_of::<T>() % 4 == 0 && std::mem::align_of::<T>() >= 4) }
    clear(table.as_mut_ptr() as usize, std::mem::size_of_val(table))
}
fn wipe(at: usize, len: usize) {
    use std::arch::x86_64::*;
    let (mut p, end) = (at as *const __m256i, at + len);
    while (p as usize) < end {
        unsafe {
            let x = _mm256_or_si256(_mm256_or_si256(*p, *p.add(1)), _mm256_or_si256(*p.add(2), *p.add(3)));
            if _mm256_testz_si256(x, x) == 0 {
                clear(p as usize, 128)
            }
            p = p.add(4);
        }
    }
}
/// The test builds look whether anything is left.
#[cfg(any(audit, tiny))]
fn cleared(at: usize, len: usize) {
    if (0..len / 8).any(|i| unsafe { *(at as *const u64).add(i) } != 0) {
        limit("AUDIT: a table still holds something after it was cleared")
    }
}
/// Long numbers are kept to the end. Where every operation is Lean's their number is that of the file's own
/// computation. An operation that is not Lean's takes a step, and leaves a number, for each unit of its argument, which
/// no memory holds: after this many bytes the file is declined.
const LONG: u64 = 1 << 30;
/// A limit of ours is hit: exit 2, whatever was going on.
#[cold]
pub fn limit(what: &str) -> ! {
    // a question the audit made up is dropped; what the judge finds is not
    #[cfg(audit)]
    if crate::engine_audit::MADE_UP.get() && !what.starts_with("AUDIT") {
        std::panic::resume_unwind(Box::new(crate::engine_audit::Dropped))
    }
    eprintln!("decline: {what}");
    std::process::exit(2)
}

/// The record of a node. It is never moved; `c` and the memos are the only things that change.
#[inline(always)]
pub fn nd(i: u32) -> &'static Rec {
    // no word with a mark gets here: whoever takes one from the pool, a key or a text has asked for the mark
    #[cfg(any(audit, tiny))]
    if i % NU != 0 {
        limit("AUDIT: a word with a mark is read as a node")
    }
    unsafe { &*rec(i) }
}
/// See `facts`; nobody else writes it.
#[inline(always)]
pub fn set_td(i: u32, td: u32) {
    unsafe { (*rec(i)).c = td }
}
#[inline(always)]
pub fn set_arg(i: u32) {
    unsafe { (*rec(i)).flags |= F_ARG }
}
#[inline(always)]
pub fn set_clean(i: u32) {
    unsafe { (*rec(i)).flags |= F_CLEAN }
}
#[inline(always)]
pub fn me(i: u32) -> &'static mut Memo {
    #[cfg(any(audit, tiny))]
    if i % NU != 0 {
        limit("AUDIT: a word with a mark is read as a node")
    }
    unsafe { &mut *entry_of(MEMOS, i) }
}
#[inline(always)]
pub fn is_file(i: u32) -> bool {
    i < E0
}
/// Number of arguments of a spine, exact.
#[inline(always)]
pub fn nargs(n: u32) -> usize {
    let r = nd(n);
    if r.nargs < NARGS_MAX {
        r.nargs as usize
    } else {
        nargs_slow(n)
    }
}
#[cold]
#[inline(never)]
fn nargs_slow(mut n: u32) -> usize {
    let mut k = 0;
    while nd(n).tag == APP {
        k += 1;
        n = nd(n).a;
    }
    k
}

/// 32 bits: no table has more slots than that (`rehash`). The assembler loop of `read_fast` has the same function.
#[inline(always)]
pub fn hash(tag: u8, a: u32, b: u32, c: u32) -> usize {
    use std::arch::x86_64::*;
    unsafe {
        let seed = if c == 0 { tag as u32 } else { _mm_crc32_u32(tag as u32, c) };
        _mm_crc32_u64(seed as u64, a as u64 | (b as u64) << 32) as usize
    }
}

// Keep the digest beside the immutable literal so table growth never rereads its limbs.
// Equal hashes still require equality of the complete natural number.
#[derive(PartialEq, Eq)]
struct Literal(u64, Rc<Nat>);
impl std::hash::Hash for Literal {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.0);
    }
}

pub struct Exprs {
    /// ids of the file in use, 0 included: the next file node gets this id
    pub nfile: u32,
    /// the next node of the engine gets this id
    pub neng: u32,
    /// the first id for which the engine's table is too full
    pub efull: u32,
    pub ftab: usize, // slots of the file's table
    pub(crate) etab: usize,
    /// While the reader makes nodes they are nodes of the file.
    pub reading: bool,
    /// Look each node of the file up before it is made, so that equal terms keep one id. The reader leaves it out as
    /// long as the file does not repeat itself (`enter` finds that out).
    pub dedup: bool,
    /// `enter` met a node that an earlier line has made already.
    pub repeats: bool,
    /// changes when the engine's nodes are dropped: a memo that keeps ids holds it, or is cleared at the same time
    pub era: u32,
    pub bigs: Vec<Rc<Nat>>,
    /// bytes of `bigs`
    long: u64,
    /// a constant with the name of a native operation is not Lean's (prelude.rs, enable): it is unfolded, however long
    /// the numbers are
    pub foreign: bool,
    /// a native operation was left as it is because of a limit of ours (`native::Long::Over`): from now on a "no" may
    /// be wrong, and the file is declined where it would be rejected. Never cleared: memos outlive a declaration.
    pub unknown: bool,
    lit_big: crate::name::TextMap<Literal, u32>,
    pub strs: Vec<Box<str>>,
    lit_str: crate::name::TextMap<Box<str>, u32>,
    pub bytes: Vec<Box<[u8]>>,
    lit_bytes: crate::name::TextMap<Box<[u8]>, u32>,
}

/// The view of a node the rules in `ind`, `prelude` and the plain modules are written against.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Node {
    BVar(u32),
    /// serial, type, value of a `let` variable or NONE
    FVar(u32, ExprId, ExprId),
    Sort(LevelId),
    Const(NameId, LevelsId),
    App(ExprId, ExprId),
    Lam(ExprId, ExprId),         // type, body
    Pi(ExprId, ExprId),          // type, body
    Let(ExprId, ExprId, ExprId), // type, value, body
    Proj(NameId, u32, ExprId),   // structure name, field, term
    NatLit(u32),                 // the node itself: `natval`
    StrLit(u32),                 // index into `strs`
    BytesLit(u32),               // index into `bytes`
}
pub const NONE: ExprId = u32::MAX;

/// The facts of a node from those of its children, which are read by `kid`.
#[inline(always)]
fn facts(tag: u8, a: u32, b: u32, c: u32, id: u32, lp: bool) -> Rec {
    let mut r = Rec { mask: 0, a, b, c, head: id, cell: 0, range: 0, tag, flags: 0, nargs: 0, work: 0 };
    let up = |x: &Rec| {
        if x.range < RANGE_MAX {
            x.range.saturating_sub(1)
        } else {
            (x.extent() - 1).min(RANGE_MAX as u32) as u16
        }
    };
    let under = |x: &Rec| x.mask >> 1 | if x.range as u32 > MASK_BITS { 1 << (MASK_BITS - 1) } else { 0 };
    match tag {
        APP => {
            let (f, x) = (nd(a), nd(b));
            r.mask = f.mask | x.mask;
            r.head = f.head;
            r.cell = f.cell.max(x.cell);
            r.range = f.range.max(x.range);
            r.flags = f.flags | x.flags;
            r.nargs = if f.nargs < NARGS_MAX { f.nargs + 1 } else { NARGS_MAX };
            r.work = f.work.saturating_add(x.work);
        }
        LAM | PI => {
            let (f, x) = (nd(a), nd(b));
            r.mask = f.mask | under(x);
            r.cell = f.cell.max(x.cell);
            r.range = f.range.max(up(x));
            r.flags = f.flags | x.flags;
            r.work = f.work.saturating_add(x.work);
        }
        LET => {
            let (f, v, x) = (nd(a), nd(b), nd(c));
            r.mask = f.mask | v.mask | under(x);
            r.cell = f.cell.max(x.cell).max(v.cell);
            r.range = f.range.max(v.range).max(up(x));
            r.flags = f.flags | x.flags | v.flags;
            r.work = f.work.saturating_add(x.work).saturating_add(v.work);
        }
        PROJ => {
            let x = nd(c);
            r.mask = x.mask;
            r.cell = x.cell;
            r.range = x.range;
            r.flags = x.flags;
            r.work = x.work;
        }
        BVAR => {
            r.mask = 1 << a.min(MASK_BITS - 1);
            if a > MASK_BITS - 1 {
                r.flags = F_WIDE
            }
            r.range = if a < RANGE_MAX as u32 - 1 { a as u16 + 1 } else { RANGE_MAX };
        }
        SORT | CONST => {
            r.flags = if lp { F_LP } else { 0 };
        }
        CELL => {
            if b >= u16::MAX as u32 - 1 {
                limit("too many open binders")
            }
            // the type of a variable can mention variables of a higher number: the engine names them by type and count
            // (`e_serial`)
            r.cell = (b as u16 + 1).max(nd(a).cell).max(if c == 0 { 0 } else { nd(c).cell });
            r.flags = if c == 0 { F_CELL } else { 0 };
        }
        _ => {}
    }
    // a new node owes its own checks whatever its children are
    r.flags &= F_JOIN;
    r.work = if r.range == 0 && r.flags & F_LP == 0 { 0 } else { r.work.saturating_add((tag != APP) as u8) };
    r
}

/// The engine's table of so many slots, a power of two, is half full when this id is given out.
fn efull(etab: usize) -> u32 {
    E0 + id_of(etab as u32 / 2)
}
impl Exprs {
    /// `bytes`: size of the export, for the size of the file's table.
    pub fn new(bytes: usize) -> Exprs {
        map_fixed(BASE, HEAP_END - BASE);
        // Reserve twice the estimated node count for shorter linear probes. Keep the 2/3 growth rule.
        let slots = (bytes / 20).next_power_of_two().clamp(1 << 16, 1 << 30);
        Exprs {
            nfile: id_of(1),
            neng: E0,
            ftab: slots,
            efull: efull(ETAB_MIN),
            etab: ETAB_MIN,
            reading: false,
            dedup: true,
            repeats: false,
            era: 1,
            bigs: vec![],
            long: 0,
            foreign: false,
            unknown: false,
            lit_big: Default::default(),
            strs: vec![],
            lit_str: Default::default(),
            bytes: vec![],
            lit_bytes: Default::default(),
        }
    }
    pub fn len(&self) -> usize {
        (number_of(self.nfile) + self.made()) as usize
    }
    /// The node of this expression of the file (they count from 0), if there is one so far.
    #[inline(always)]
    pub fn of_file(&self, index: u32) -> Option<u32> {
        (index < number_of(self.nfile) - 1).then(|| id_of(index + 1))
    }
    /// How many nodes the engine has made.
    #[inline(always)]
    pub fn made(&self) -> u32 {
        number_of(self.neng - E0)
    }
    /// How many nodes the file has so far, "none" among them.
    #[inline(always)]
    pub fn filed(&self) -> usize {
        number_of(self.nfile) as usize
    }
    #[inline]
    pub fn get(&self, e: ExprId) -> Node {
        let r = nd(e);
        match r.tag {
            BVAR => Node::BVar(r.a),
            SORT => Node::Sort(r.a),
            CONST => Node::Const(r.a, r.b),
            APP => Node::App(r.a, r.b),
            LAM => Node::Lam(r.a, r.b),
            PI => Node::Pi(r.a, r.b),
            LET => Node::Let(r.a, r.b, r.c),
            PROJ => Node::Proj(r.a, r.b, r.c),
            NAT => Node::NatLit(e),
            STR => Node::StrLit(r.a),
            BYTES => Node::BytesLit(r.a),
            CELL => Node::FVar(r.b, r.a, if r.c == 0 { NONE } else { r.c }),
            _ => panic!("node 0 is read"),
        }
    }
    /// One more than the highest loose variable, exact.
    #[inline]
    pub fn loose(&self, e: ExprId) -> u32 {
        let r = nd(e).range;
        if r == RANGE_MAX {
            exact_extent(nd(e))
        } else {
            r as u32
        }
    }
    #[inline]
    pub fn closed(&self, e: ExprId) -> bool {
        nd(e).range == 0
    }
    #[inline]
    pub fn has_param(&self, e: ExprId) -> bool {
        nd(e).flags & F_LP != 0
    }
    #[inline]
    pub fn has_fvar(&self, e: ExprId) -> bool {
        nd(e).cell != 0
    }
    #[inline]
    pub fn open_fvar(&self, e: ExprId) -> bool {
        nd(e).flags & F_CELL != 0
    }

    // ------------------------------------------------------------------------------------------ making nodes
    /// The node with this content: the one that is there, or a new one (`lp`: the level or list holds a parameter).
    #[inline(always)]
    pub fn mk(&mut self, tag: u8, a: u32, b: u32, c: u32, lp: bool) -> u32 {
        match tag {
            APP => self.app(a, b),
            LAM | PI => self.binder(tag, a, b),
            _ => self.mk_any(tag, a, b, c, lp),
        }
    }
    /// `mk` for an application: 9 of 10 nodes are one. A child made by the engine says that the node is not in the
    /// file, and that nobody is reading.
    #[inline(never)]
    pub fn app(&mut self, a: u32, b: u32) -> u32 {
        if a | b < E0 {
            return self.mk_any(APP, a, b, 0, false);
        }
        match find2(self.etab, hash(APP, a, b, 0), APP, a, b) {
            Ok(id) => id,
            Err(slot) => self.app_new(a, b, slot),
        }
    }
    /// A new application of the engine; `slot` is where it goes into the table.
    #[inline(never)]
    fn app_new(&mut self, a: u32, b: u32, slot: usize) -> u32 {
        let id = self.neng;
        // half full: `mk_any` makes the table larger; at its largest that is E_MAX nodes, where `mk_any` ends the run
        if id >= self.efull {
            return self.mk_any(APP, a, b, 0, false);
        }
        unsafe {
            app_facts(rec(id), a, b);
            #[cfg(audit)]
            {
                let w = |r: &Rec| *(r as *const Rec as *const [u64; 4]);
                if w(&facts(APP, a, b, 0, id, false)) != w(nd(id)) {
                    limit("AUDIT: the facts of an application")
                }
            }
            *ETAB.add(slot) = id;
        }
        self.neng = id + NU;
        id
    }
    /// The same for LAM and PI.
    #[inline(never)]
    pub fn binder(&mut self, tag: u8, a: u32, b: u32) -> u32 {
        if a | b < E0 {
            return self.mk_any(tag, a, b, 0, false);
        }
        let slot = match find2(self.etab, hash(tag, a, b, 0), tag, a, b) {
            Ok(id) => return id,
            Err(slot) => slot,
        };
        let id = self.neng;
        if id >= self.efull {
            return self.mk_any(tag, a, b, 0, false);
        }
        unsafe {
            *rec(id) = if tag == LAM { facts(LAM, a, b, 0, id, false) } else { facts(PI, a, b, 0, id, false) };
            *ETAB.add(slot) = id;
        }
        self.neng = id + NU;
        id
    }
    #[inline(never)]
    fn mk_any(&mut self, tag: u8, a: u32, b: u32, c: u32, lp: bool) -> u32 {
        let h = hash(tag, a, b, c);
        if self.reading {
            if !self.dedup {
                let id = self.put_file(tag, a, b, c, lp);
                self.enter(id);
                return id;
            }
            if self.filed() * 3 > self.ftab * 2 {
                self.grow(true)
            }
            return find(FTAB, self.ftab, h, tag, a, b, c).unwrap_or_else(|slot| {
                let id = self.put_file(tag, a, b, c, lp);
                unsafe { *FTAB.add(slot) = id }
                id
            });
        }
        // a node over a node of the engine is not in the file
        let kids = match tag {
            APP | LAM | PI => a | b,
            LET => a | b | c,
            PROJ => c,
            CELL => E0,
            _ => 0,
        };
        if kids < E0 {
            if let Ok(id) = find(FTAB, self.ftab, h, tag, a, b, c) {
                return id;
            }
        }
        match find(ETAB, self.etab, h, tag, a, b, c) {
            Ok(id) => id,
            Err(slot) => {
                let id = self.neng;
                if self.made() >= E_MAX {
                    limit("too many terms")
                }
                unsafe {
                    *rec(id) = facts(tag, a, b, c, id, lp);
                    *ETAB.add(slot) = id;
                }
                if self.made() as usize * 2 > self.etab {
                    self.neng += NU;
                    self.grow(false)
                } else {
                    self.neng += NU
                }
                id
            }
        }
    }
    /// The next node of the file, without a look at the table.
    pub fn put_file(&mut self, tag: u8, a: u32, b: u32, c: u32, lp: bool) -> u32 {
        let id = self.nfile;
        if id >= F_END {
            limit("too many expressions")
        }
        let mut r = facts(tag, a, b, c, id, lp);
        r.flags |= F_OK | if matches!(tag, LET | PROJ | NAT) { 0 } else { F_TD };
        unsafe { *rec(id) = r }
        self.nfile += NU;
        id
    }
    /// Enter a node of the file into the table, before the engine makes its next node. If an earlier node says the
    /// same, the file repeats itself: `repeats`. Then both must not stay (`drop_file`), for the rules take different
    /// ids of the file for different terms.
    #[inline(always)]
    pub fn enter(&mut self, id: u32) {
        if self.filed() * 3 > self.ftab * 2 {
            self.grow(true)
        }
        let r = nd(id);
        let mask = self.ftab - 1;
        let mut i = hash(r.tag, r.a, r.b, key_c(r)) & mask;
        loop {
            let slot = unsafe { &mut *FTAB.add(i) };
            if *slot == 0 {
                *slot = id;
                return;
            }
            let old = nd(*slot);
            if (old.a, old.b, old.tag) == (r.a, r.b, r.tag) && key_c(old) == key_c(r) {
                // `*slot == id`: `grow` was here. For a test (`--cfg twins`) every line keeps an id of its own, the
                // table has the first
                if *slot != id && !cfg!(twins) {
                    self.repeats = true
                }
                return;
            }
            i = (i + 1) & mask;
        }
    }
    /// Debugging: how many of the file's nodes are not in the table. (With `--cfg twins` a later equal line is not.)
    #[cold]
    pub fn missing(&self) -> usize {
        ids(id_of(1), self.nfile)
            .filter(|&id| {
                let r = nd(id);
                find(FTAB, self.ftab, hash(r.tag, r.a, r.b, key_c(r)), r.tag, r.a, r.b, key_c(r)) != Ok(id)
            })
            .count()
    }
    /// The table has room for the file's nodes up to this number without growing.
    #[inline(always)]
    pub fn room(&mut self, nodes: usize) {
        while nodes * 3 > self.ftab * 2 {
            self.grow(true)
        }
    }
    /// Take the nodes first .. end out of the table again, the last one first: then it is what it was before they came.
    #[cold]
    pub fn leave(&mut self, first: u32, end: u32) {
        let mask = self.ftab - 1;
        for id in ids(first, end).rev() {
            let r = nd(id);
            let mut i = hash(r.tag, r.a, r.b, key_c(r)) & mask;
            loop {
                let slot = unsafe { &mut *FTAB.add(i) };
                if *slot == id {
                    *slot = 0
                }
                if *slot == 0 {
                    break;
                } // or it was a repetition and not entered
                i = (i + 1) & mask;
            }
        }
    }
    /// Forget the file's nodes from `first` on.
    pub fn drop_file(&mut self, first: u32) {
        let n = number_of(self.nfile - first) as usize;
        unsafe {
            clear(rec(first) as usize, n * 32);
            clear(lps(first) as usize, n * 4);
        }
        self.nfile = first;
        self.rehash(true, self.ftab);
    }
    #[cold]
    #[inline(never)]
    fn grow(&mut self, file: bool) {
        self.rehash(file, if file { 2 * self.ftab } else { (2 * self.etab).max(ETAB_BIG) });
    }
    fn rehash(&mut self, file: bool, new: usize) {
        let (tab, old, from, to) =
            if file { (FTAB, self.ftab, id_of(1), self.nfile) } else { (ETAB, self.etab, E0, self.neng) };
        if new > if file { 1 << 30 } else { 1 << ETAB_BITS } {
            limit("too many terms for the table")
        }
        clear(tab as usize, old * 4);
        #[cfg(any(audit, tiny))]
        cleared(tab as usize, new * 4);
        for id in ids(from, to) {
            let r = nd(id);
            let h = hash(r.tag, r.a, r.b, key_c(r));
            let mut i = h & (new - 1);
            unsafe {
                while *tab.add(i) != 0 {
                    i = (i + 1) & (new - 1)
                }
                *tab.add(i) = id;
            }
        }
        if file {
            self.ftab = new;
            crate::engine_loop::loop_ftab(new)
        } else {
            (self.etab, self.efull) = (new, efull(new))
        }
    }
    /// Drop every node the engine made, and all memos of the engine. Only between declarations; whoever keeps ids of
    /// the engine elsewhere clears them at the same moment (`Kernel::clear_engine`).
    pub fn reset(&mut self) {
        let n = self.made() as usize;
        // a little more than what is in use: a record is written before it is known whether the node is new
        clear(rec(E0) as usize, n * 32 + 8192);
        wipe(MEMOS as usize, self.filed() * 16 + 8192);
        clear(entry_of(MEMOS, E0) as usize, n * 16 + 8192);
        clear(ETAB as usize, self.etab * 4);
        #[cfg(any(audit, tiny))]
        {
            const MORE: usize = 1 << 16; // and behind the end
            cleared(rec(E0) as usize, n * 32 + MORE);
            cleared(MEMOS as usize, self.filed() * 16 + MORE);
            cleared(entry_of(MEMOS, E0) as usize, n * 16 + MORE);
            cleared(ETAB as usize, self.etab * 4 + MORE);
        }
        self.neng = E0;
        (self.etab, self.efull) = (ETAB_MIN, efull(ETAB_MIN));
        self.era = self.era.checked_add(1).expect("too many resets");
    }

    // ------------------------------------------------------------------------------------------ literals
    pub fn natval(&self, e: ExprId) -> Rc<Nat> {
        let r = nd(e);
        if r.c == 0 {
            Rc::new(Nat::from_u64(r.a as u64 | (r.b as u64) << 32))
        } else {
            self.bigs[r.a as usize].clone()
        }
    }
    /// The value of a literal under 2^64.
    #[inline(always)]
    pub fn small(r: &Rec) -> Option<u64> {
        if r.c == 0 {
            Some(r.a as u64 | (r.b as u64) << 32)
        } else {
            None
        }
    }
    pub fn str(&self, i: u32) -> &str {
        &self.strs[i as usize]
    }
    pub fn bytes(&self, i: u32) -> &[u8] {
        &self.bytes[i as usize]
    }
}
/// The third word of a node as far as it is part of its content.
#[inline(always)]
pub fn key_c(r: &Rec) -> u32 {
    if r.tag == APP || r.tag == CONST {
        0
    } else {
        r.c
    }
}
#[inline(always)]
fn find(tab: *mut u32, slots: usize, h: usize, tag: u8, a: u32, b: u32, c: u32) -> Result<u32, usize> {
    let mask = slots - 1;
    let mut i = h & mask;
    loop {
        let id = unsafe { *tab.add(i) };
        if id == 0 {
            return Err(i);
        }
        let r = nd(id);
        if r.a == a && r.b == b && r.tag == tag && key_c(r) == c {
            return Ok(id);
        }
        i = (i + 1) & mask;
    }
}
/// `find` among the engine's nodes for a tag whose content is the two words `a` and `b`.
#[inline(always)]
fn find2(slots: usize, h: usize, tag: u8, a: u32, b: u32) -> Result<u32, usize> {
    let (mask, key) = (slots - 1, a as u64 | (b as u64) << 32);
    let mut i = h & mask;
    loop {
        let id = unsafe { *ETAB.add(i) };
        if id == 0 {
            return Err(i);
        }
        let r = nd(id);
        if unsafe { *(&r.a as *const u32 as *const u64) } == key && r.tag == tag {
            return Ok(id);
        }
        i = (i + 1) & mask;
    }
}
/// `facts(APP, a, b, ..)` written to `to`, on whole words. `work` needs no case for closed terms: it is 0 on both sides
/// then. Is the record of an application what `facts` makes of its parts? (Yes for every other node.)
#[cfg(any(audit, shadow))]
pub fn app_is_right(id: u32) -> bool {
    let r = nd(id);
    let w = |r: &Rec| unsafe { *(r as *const Rec as *const [u64; 4]) };
    r.tag != APP || w(&facts(APP, r.a, r.b, 0, id, false)) == w(r)
}
#[inline(always)]
unsafe fn app_facts(to: *mut Rec, a: u32, b: u32) {
    if cfg!(narrow) {
        *to = facts(APP, a, b, 0, 0, false);
        (*to).head = nd(a).head;
        return;
    }
    use std::arch::x86_64::*;
    #[repr(C, align(16))]
    // the second half of Rec: c, head, cell, range, tag, flags, nargs, work
    struct W(u32, u32, u16, u16, u8, u8, u8, u8);
    static KEEP: W = W(0, 0, 0, 0, 0, F_JOIN, 0, 0);
    static WORK: W = W(0, 0, 0, 0, 0, 0, 0, 255);
    static ONE: W = W(0, 0, 0, 0, APP, 0, 1, 0);
    let ld = |w: &W| _mm_load_si128(w as *const W as *const __m128i);
    let half = |i: u32| _mm_load_si128((rec(i) as *const __m128i).add(1));
    let (f, x) = (half(a), half(b));
    let one = ld(&ONE);
    let up = _mm_max_epu16(f, x); // cell, range
    let sum = _mm_adds_epu8(f, _mm_or_si128(_mm_and_si128(x, ld(&WORK)), one)); // nargs, work
    let tf = _mm_or_si128(_mm_and_si128(_mm_or_si128(f, x), ld(&KEEP)), one); // tag, flags
                                                                              // halves of 16 bits: 0 1 = c, 2 3 = head,
                                                                              // 4 = cell, 5 = range, 6 = tag and flags,
                                                                              // 7 = nargs and work
    let r =
        _mm_blend_epi16::<0b0011_0000>(_mm_blend_epi16::<0b1000_1100>(tf, _mm_blend_epi16::<0b0000_1100>(sum, f)), up);
    (*to).mask = nd(a).mask | nd(b).mask;
    *(&mut (*to).a as *mut u32 as *mut u64) = a as u64 | (b as u64) << 32;
    _mm_store_si128((to as *mut __m128i).add(1), r);
}
impl Rec {
    #[inline(always)]
    pub(crate) fn extent(&self) -> u32 {
        if self.range < RANGE_MAX {
            self.range as u32
        } else {
            exact_extent(self)
        }
    }

    // A compact span larger than the depth already proves an open term.
    #[inline(always)]
    pub(crate) fn bound_by(&self, depth: u32) -> bool {
        self.range as u32 <= depth && (self.range != RANGE_MAX || exact_extent(self) <= depth)
    }
}

#[cold]
#[inline(never)]
fn exact_extent(root: &Rec) -> u32 {
    // Only traverse saturated children. An unsaturated child is exact,
    // including the effect of every binder below it.
    // Bound cumulative work when many consecutive binders saturate.
    // The checker processes one export per process on a single thread.
    thread_local! {
        static LEFT: std::cell::Cell<usize> = const { std::cell::Cell::new(1 << 24) };
    }
    let mut seen = std::collections::HashSet::new();
    let mut stack = Vec::new();
    let mut top = 0u32;
    let (mut r, mut d) = (root, 0u32);
    loop {
        match r.tag {
            BVAR => top = top.max(r.a.saturating_add(1).saturating_sub(d)),
            APP => stack.extend([(r.a, d), (r.b, d)]),
            LAM | PI => stack.extend([(r.a, d), (r.b, d + 1)]),
            LET => stack.extend([(r.a, d), (r.b, d), (r.c, d + 1)]),
            PROJ => stack.push((r.c, d)),
            _ => limit("unexpected saturated expression"),
        }
        loop {
            let Some((x, depth)) = stack.pop() else {
                LEFT.with(|left| {
                    let Some(rest) = left.get().checked_sub(seen.len() + 1) else {
                        limit("deep expression traversal budget exhausted")
                    };
                    left.set(rest);
                });
                return top;
            };
            r = nd(x);
            d = depth;
            if r.range < RANGE_MAX {
                top = top.max((r.range as u32).saturating_sub(d));
            } else if seen.insert((x, d)) {
                if seen.len() > 1 << 20 { limit("too many deep expression paths"); }
                break;
            }
        }
    }
}

impl Kernel {
    #[inline]
    pub fn node(&self, e: ExprId) -> Node {
        self.ex.get(e)
    }
    /// The same term, whatever the ids: two ids can name one term (a line that is repeated, a node of the engine made
    /// before the file's). Rules that call a term wrong because it is not the expected one ask this, never `!=`.
    pub fn same_term(&mut self, a: ExprId, b: ExprId) -> bool {
        a == b || {
            let mut m = IdMap::default();
            self.canon(a, &mut m) == self.canon(b, &mut m)
        }
    }
    pub fn same_terms(&mut self, a: &[ExprId], b: &[ExprId]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| self.same_term(x, y))
    }
    /// The one id all copies of this term have until the file goes on. Variables of a context are what they are.
    pub fn canon(&mut self, e: ExprId, m: &mut IdMap<ExprId, ExprId>) -> ExprId {
        if let Some(&c) = m.get(&e) {
            return c;
        }
        let r = *nd(e);
        let lp = r.flags & F_LP != 0;
        let n = match r.tag {
            APP | LAM | PI => {
                let (x, y) = (self.canon(r.a, m), self.canon(r.b, m));
                self.ex.mk(r.tag, x, y, 0, false)
            }
            LET => {
                let (x, y, z) = (self.canon(r.a, m), self.canon(r.b, m), self.canon(r.c, m));
                self.ex.mk(LET, x, y, z, false)
            }
            PROJ => {
                let x = self.canon(r.c, m);
                self.ex.mk(PROJ, r.a, r.b, x, false)
            }
            CELL => e,
            CONST => self.ex.mk(CONST, r.a, r.b, 0, lp),
            _ => self.ex.mk(r.tag, r.a, r.b, r.c, lp),
        };
        m.insert(e, n);
        n
    }
    pub fn mk_bvar(&mut self, i: u32) -> ExprId {
        self.ex.mk(BVAR, i, 0, 0, false)
    }
    pub fn mk_sort(&mut self, l: LevelId) -> ExprId {
        let p = self.lv.has_param(l);
        self.ex.mk(SORT, l, 0, 0, p)
    }
    pub fn mk_const(&mut self, n: NameId, ls: LevelsId) -> ExprId {
        let p = self.lv.list_has_param(ls);
        self.ex.mk(CONST, n, ls, 0, p)
    }
    #[inline]
    pub fn mk_app(&mut self, f: ExprId, a: ExprId) -> ExprId {
        self.ex.mk(APP, f, a, 0, false)
    }
    pub fn mk_apps(&mut self, f: ExprId, args: &[ExprId]) -> ExprId {
        args.iter().fold(f, |f, &a| self.mk_app(f, a))
    }
    pub fn mk_lam(&mut self, t: ExprId, b: ExprId) -> ExprId {
        self.ex.mk(LAM, t, b, 0, false)
    }
    pub fn mk_pi(&mut self, t: ExprId, b: ExprId) -> ExprId {
        self.ex.mk(PI, t, b, 0, false)
    }
    pub fn mk_let(&mut self, t: ExprId, v: ExprId, b: ExprId) -> ExprId {
        self.ex.mk(LET, t, v, b, false)
    }
    pub fn mk_proj(&mut self, s: NameId, i: u32, e: ExprId) -> ExprId {
        self.ex.mk(PROJ, s, i, e, false)
    }
    pub fn mk_nat64(&mut self, v: u64) -> ExprId {
        self.ex.mk(NAT, v as u32, (v >> 32) as u32, 0, false)
    }
    pub fn mk_nat(&mut self, n: impl Into<Rc<Nat>>) -> ExprId {
        let n: Rc<Nat> = n.into();
        if let Some(v) = n.to_u64() {
            return self.mk_nat64(v);
        }
        let ex = &mut self.ex;
        use std::collections::hash_map::Entry;
        let i = match ex.lit_big.entry(Literal(n.literal_digest(), n)) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(e) => {
                let n = &e.key().1;
                let i = ex.bigs.len() as u32;
                ex.long += n.bits() / 8;
                if ex.long > LONG && ex.foreign {
                    limit("long numbers under an operation that is not Lean's")
                }
                ex.bigs.push(n.clone());
                e.insert(i);
                i
            }
        };
        ex.mk(NAT, i, 0, 1, false)
    }
    pub fn mk_str(&mut self, s: &str) -> ExprId {
        let ex = &mut self.ex;
        let i = match ex.lit_str.get(s) {
            Some(&i) => i,
            None => {
                let i = ex.strs.len() as u32;
                ex.strs.push(s.into());
                ex.lit_str.insert(s.into(), i);
                i
            }
        };
        ex.mk(STR, i, 0, 0, false)
    }
    pub fn mk_bytes(&mut self, s: &[u8]) -> ExprId {
        let ex = &mut self.ex;
        let i = match ex.lit_bytes.get(s) {
            Some(&i) => i,
            None => {
                let i = ex.bytes.len() as u32;
                ex.bytes.push(s.into());
                ex.lit_bytes.insert(s.into(), i);
                i
            }
        };
        ex.mk(BYTES, i, 0, 0, false)
    }
    /// A free variable by its number, type and value (0: none).
    pub fn mk_cell(&mut self, ty: ExprId, serial: u32, val: ExprId) -> ExprId {
        self.ex.mk(CELL, ty, serial, val, false)
    }

    /// The head of an application and its arguments in order: `f a b` gives `(f, [a, b])`.
    pub fn spine(&self, e: ExprId) -> (ExprId, Vec<ExprId>) {
        let n = nargs(e);
        let mut args = vec![0; n];
        let mut x = e;
        for i in (0..n).rev() {
            args[i] = nd(x).b;
            x = nd(x).a;
        }
        (x, args)
    }
    #[inline]
    pub fn head(&self, e: ExprId) -> ExprId {
        nd(e).head
    }

    /// Open a binder: a free variable for its bound one. It must be paired with `close(1)`. The variable's number is
    /// the number of binders open now, so it cannot occur in anything built before; the same binder opened twice at
    /// the same depth gives the same variable, so the caches hit.
    pub fn open(&mut self, ty: ExprId) -> ExprId {
        let v = self.mk_cell(ty, self.depth, 0);
        self.depth += 1;
        v
    }
    /// The same for `let x : ty := val`: weak head reduction replaces this variable by its value.
    pub fn open_let(&mut self, ty: ExprId, val: ExprId) -> ExprId {
        let v = self.mk_cell(ty, self.depth, val);
        self.depth += 1;
        v
    }
    /// Close the last `n` binders. Whoever returns a term from inside must have abstracted the variables first.
    /// After an error the depth does not matter: `end_decl` resets it.
    pub fn close(&mut self, n: u32) {
        self.depth -= n;
    }
}
/// Does this run judge the present declaration? Always false but in the audit build, and there false for the
/// declarations of other parts (`LKE_AUDIT_PART`), which go the way of the normal build. A macro, so that the normal
/// build has the constant in this place.
macro_rules! asks {
    ($k:expr) => {{
        #[cfg(audit)]
        {
            !$k.audit_skip()
        }
        #[cfg(not(audit))]
        {
            false
        }
    }};
}
pub(crate) use asks;

#[test]
fn literal_table_resolves_digest_collisions() {
    let a = Rc::new(Nat::from_u64(1).shl(100));
    let b = Rc::new(Nat::from_u64(3).shl(100));
    let mut table = crate::name::TextMap::default();
    table.insert(Literal(17, a.clone()), 1u32);
    table.insert(Literal(17, b.clone()), 2);
    table.reserve(4096);
    assert_eq!(table.get(&Literal(17, Rc::new((*a).clone()))), Some(&1));
    assert_eq!(table.get(&Literal(17, b)), Some(&2));
}
