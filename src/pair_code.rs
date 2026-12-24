//! Programs: their tables and how they are run.
//!
//! A program says of two spines f and x whether the type f wants and the type of x are one term. It has four parts, and
//! all of them must hold:
//! 1. *Visits*, four at a time in a layer: the node in one cell is read, and its words `a` and `b` go to two new cells.
//!    So a spine is taken apart from its end. A layer reads only what earlier ones brought.
//! 2. *Terms*, eight at a time: kind and number of arguments of the node in a cell (`S`); a cell and a constant (`K`);
//!    two cells (`C`); the kind and number of arguments below a head that is a variable (`O`).
//! 3. *Levels*, eight at a time, before them what `succ`, `max`, `imax` give.
//! 4. *Lifted terms*: the node in one cell is the one in another, read some binders further in.
//!
//! A visit steps through nodes before anybody knows what they are: every `nd(u32)` can be read (module
//! `tables`), and nothing that was brought counts unless kind and number of arguments (`S`) hold for each node on
//! the way. The levels are looked at only when all terms hold: only then is a word that says which list to read known
//! to be the number of a list.
//!
//! **The window**: words at a fixed address, so that a gather with one base reaches the cells of the check that runs
//! and the levels of all heads and lists. A level is a word of it, at the place (word in a cell) + (row): the cell
//! holds the number of a head's record, or of a list of levels, or 0.
use super::compile::Sc;
use super::run::*;
use crate::heap::*;
use crate::info::*;
use crate::kernel::*;
use crate::level::LNode;
use std::arch::x86_64::*;
use std::ptr::{addr_of, addr_of_mut};

/// The build `--cfg tiny` has tables so small that the small tests fill and empty them all the time; `--cfg tiny_pair`
/// only those of this module, so that long runs get through.
pub const TINY: bool = cfg!(any(tiny, tiny_pair));
const fn bits(b: u32, tiny: u32) -> u32 {
    if TINY {
        tiny
    } else {
        b
    }
}
pub const CB: u32 = bits(21, 3); // program cache: entries of 32 bytes
const WORDS: usize = if TINY { ROOM + 3000 } else { 1 << 26 };
/// The longest program is shorter (`pair_compile` has the sizes of its parts).
pub const ROOM: usize = 4608;
pub const HEADB: u32 = bits(19, 4);
pub const OPB: u32 = bits(16, 2);
pub const LIFTB: u32 = bits(18, 2);
pub const NOLEVEL: u32 = if TINY { 96 } else { 1 << 28 };
/// Kind and number of arguments in the last word of a record.
pub const SIG: u32 = 0x00ff_00ff;
/// The number of arguments there.
pub const SIG_N: u32 = 0x00ff_0000;
/// An application with so many arguments that nobody has counted them.
pub const SIG_FULL: u32 = (NARGS_MAX as u32) << 16 | APP as u32;

pub const WIN_AT: usize = 0x3400_0000_0000;
pub const WIN: *mut u32 = WIN_AT as *mut u32;
pub const WIN_BYTES: usize = 4 * (W_LISTS as usize + (8 << ROW_L));
/// Layers of a program at most; their cells, and behind them the results of level operations.
pub const LAYERS: usize = 120;
pub const CEND: usize = C_MADE as usize + 32;
/// The first of the cells for results of level operations.
pub const C_MADE: u32 = 8 * (LAYERS as u32 + 1);
// Cells 0 to 3: the words of f, then of x (layer 0). Layer t has the cells from 8 t on.
/// The numbers of the records of both heads (`HEADS`), and a word that is always 0.
pub const C_HEAD: u32 = 4;
pub const C_ZERO: u32 = 6;
/// Row q of the heads: word q of each record; row j of the lists: level j of each list.
pub const W_HEADS: u32 = 1 << 24;
pub const W_LISTS: u32 = 1 << 29;
pub const ROW_H: u32 = 19;
const ROW_L: u32 = 26; // no list has a larger number (`Levels::mk_list`)
const _: () = assert!(ROW_L + 3 <= 29 && HEADB < 29);
const _: () = assert!(HEADB <= ROW_H && W_HEADS + (24 << ROW_H) <= W_LISTS && CEND < W_HEADS as usize);
#[inline(always)]
pub const fn row_head(q: u32) -> u32 {
    W_HEADS + (q << ROW_H)
}
#[inline(always)]
pub const fn row_list(j: u32) -> u32 {
    W_LISTS + (j << ROW_L)
}

#[repr(C, align(64))]
pub struct Al<T>(pub T);
/// run: the machine code for it. off: the address of the program. kind: 0 no answer, 1 always equal, `GENERAL`, or a
/// `SMALL` one with its shape (`small_kind`).
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Ent {
    pub key: u64, // 0: empty (no node has the id 0)
    pub run: u64,
    pub off: u32,
    pub kind: u32,
}
pub const GENERAL: u32 = 2;
pub const SMALL: u32 = 3;
/// Of a head constant with levels: levels, names, successors, each by slot; then its substitution (`Levels::sub`); the
/// last word is 0.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Head(pub [u32; 32]);
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct LOp {
    pub key: u64, // 0: empty (operations are 1 to 3)
    pub r: u32,
    z: u32,
}
/// Each program is written behind the last one, where one comparison with `WORDS` bounds it: so it has a wall. The other
/// tables here are asked at a hash cut to their size.
pub static mut CODE: crate::tables::Walled<[u32; WORDS]> = crate::tables::Walled([0; WORDS], crate::tables::WALL);
/// The program cache. In front of it stands where a node goes that has no program there, by its distance (`open_front`).
#[repr(C, align(128))]
pub struct Cache {
    pub ways: [u8; 128],
    pub e: [Ent; 1 << CB],
}
pub static mut CACHE: Cache = Cache { ways: [0; 128], e: [Ent { key: 0, run: 0, off: 0, kind: 0 }; 1 << CB] };
/// Called once at the start. An entry is named by its distance from the first one, in bytes, and 31; the front has 0 for a
/// question without a program and a kind of its own for each node that asks nothing, all below 31.
unsafe fn open_front() {
    let to = |kind: i32, way: usize| {
        let at = (128 - 31 + kind + 8) as usize;
        (addr_of_mut!(CACHE) as *mut u8).add(at).cast::<u64>().write_unaligned(LKE_PAIR_WAYS[way])
    };
    to(0, 4);
    to(0xffff_ffcfu32 as i32, 5);
    to(0xffff_ff9fu32 as i32, 6);
    to(0xffff_ffdfu32 as i32, 6);
    to(0xffff_ffafu32 as i32, 7);
    to(0xffff_ffefu32 as i32, 7)
}
/// The factors of the two halves of a key (`place`).
pub const KEY_X: u32 = 0x9e37_79b1;
pub const KEY_Y: u32 = 0x85eb_ca77;
pub static mut HEADS: Al<[Head; 1 << HEADB]> = Al([Head([0; 32]); 1 << HEADB]);
pub static mut OPS: Al<[LOp; 1 << OPB]> = Al([LOp { key: 0, r: 0, z: 0 }; 1 << OPB]);
/// Lifted terms found equal: (node, node), by how much (from 1).
pub static mut LIFT: Al<[(u64, u64); 1 << LIFTB]> = Al([(0, 0); 1 << LIFTB]);
/// A place of the direct table of heads: `key` = up << 32 | ls, `head` = the number of its record (0: empty, or no
/// head). A hit is the truth: `s.heads` is written only together with this place, and a head is entered only after its
/// list is put (`see_const_slow` puts the list before `add_head`), so a hit needs no test of `s.lists`.
/// Its size and that of `SUCC_M` were chosen on fresh-lake and fresh-lean: 2^16 places of each save nothing more.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct HeadPlace {
    key: u64,
    head: u32,
}
const HEADP: usize = if TINY { 1 << 4 } else { 1 << 13 };
static mut HEAD_T: Al<[HeadPlace; HEADP]> = Al([HeadPlace { key: 0, head: 0 }; HEADP]);
/// A memo of `canon(mk(Succ(l)))` by l: (l, su), su = 0: none. The successor of a level is never 0, and `mk` and
/// `canon` give the same number for the same l for the whole run.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct SuccPlace {
    l: u32,
    su: u32,
}
const SUCCP: usize = if TINY { 1 << 4 } else { 1 << 12 };
static mut SUCC_M: Al<[SuccPlace; SUCCP]> = Al([SuccPlace { l: 0, su: 0 }; SUCCP]);
/// The nodes of the file below this one belong to lines that have begun, and stay: `facts.done`, as `pair_block` was told it. It
/// stands here because `shifted` runs below callers that hold the kernel as `self`: they do not hand it on, and nothing here
/// reads it by its address.
pub static mut BEGUN: u32 = 0;
/// The file's node for variable i; 0: there is none yet.
pub const BVS: usize = 1 << 18;
pub static mut BV: Al<[u32; BVS]> = Al([0; BVS]);

/// The head of a general program. Its layers lie in front of it, 8 bytes each, the last one next to it. Behind it: `S`, `K`, `C`, `O` blocks, level operations, level blocks, lifted terms.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Prog {
    /// where the machine code goes on: after the visits, after the terms, after the levels
    pub terms: u64,
    pub then: u64,
    pub after: u64,
    /// addresses of the level operations and of the lifted terms
    pub levels: u32,
    pub lifts: u32,
    pub layers: u8,
    pub s: u8, // blocks
    pub k: u8,
    pub c: u8,
    pub o: u8,
    pub ops: u8,
    pub lv: u8,
    pub pad: u8,
    pub nlifts: u64,
}
/// Eight cells and what the last word of the node in each says.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Consts {
    pub at: [u16; 8],
    pub is: [u32; 8],
}
/// Eight pairs of cells; the two words and `is` give 0 together (exclusive or). In an `O` block: the node in `l` has the
/// arguments of the one in `r` and `is` more.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Pairs {
    pub l: [u16; 8],
    pub r: [u16; 8],
    pub is: [u32; 8],
}
/// A level is made: the words at (cell bx) + ox and (cell by) + oy, each with its constant put on, the operation in
/// bits 28 and up of the second one.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LevelOp {
    pub bx: u16,
    pub by: u16,
    pub ox: u32,
    pub oy: u32,
    pub cx: u32,
    pub cy: u32,
    pub to: u32,
}
/// Eight equalities of levels: the word at (cell l) + ol, the word at (head r) + or, and `is` give 0 together. `r` has
/// the bytes that bring the number of a head's record (`HEAD_BYTES`), or `NO_BYTES`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Levels8 {
    pub l: [u16; 8],
    pub ol: [u32; 8],
    pub r: [u32; 8],
    pub or: [u32; 8],
    pub is: [u32; 8],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Lifted {
    pub x: u16,
    pub v: u16,
    pub by: u32,
}
/// A program without visits: up to four equalities between the last four arguments of f, those of x, and constants;
/// then up to eight between words of the records of both heads.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Small {
    pub f: [u32; 4], // bytes that bring an argument, or `NO_BYTES`
    pub x: [u32; 4],
    pub is: [u32; 4],
    pub lf: [u8; 8],
    pub lx: [u8; 8],
    pub lis: [u32; 8],
}
/// What `vpshufb` takes: word i of its operand; nothing, which is 0.
pub const HEAD_BYTES: u32 = 0x0302_0100;
pub const NO_BYTES: u32 = 0x8080_8080;
#[inline(always)]
pub const fn word_bytes(i: u32) -> u32 {
    HEAD_BYTES + i * 0x0404_0404
}
/// The kind of a small program: arguments of f and x it reads, whether it has levels.
#[inline(always)]
pub const fn small_kind(da: u32, db: u32, lv: bool) -> u32 {
    SMALL | da << 8 | db << 12 | (lv as u32) << 16
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Stat {
    pub asked: u64,
    pub settled: u64,
    pub ctx: u64,
    pub ctx_settled: u64,
    pub miss: u64,
    pub ctx_miss: u64,
    pub restarts: u64,
    pub by_level: u64,
    pub ops: u64,
    pub lifts: u64,
    pub stop: [u64; 16],
}
pub struct St {
    pub clen: usize,
    heads: IdMap<(u32, u32), u32>,
    nheads: u32,
    slots: Vec<u32>, // by a parameter's name: its slot number + 1; 0: none yet
    nslots: u32,     // distinct names given a slot
    lists: Vec<bool>,
    /// file nodes of `Nat`, `String`, `ByteArray`, once literals are allowed
    pub lits: [u32; 3],
    pub st: Stat,
}
static mut ST: Option<St> = None;
/// Counts of what happened: only the audit build has them, they cost some instructions a question.
pub const COUNT: bool = cfg!(audit);
#[inline(always)]
pub fn st() -> &'static mut St {
    unsafe {
        let s = &mut *addr_of_mut!(ST);
        if s.is_none() {
            start(s)
        }
        s.as_mut().unwrap_unchecked()
    }
}
#[cold]
#[inline(never)]
fn start(s: &mut Option<St>) {
    *s = Some(St {
        clen: 2, // programs lie at multiples of 8 bytes, and 0 is none
        heads: Default::default(),
        nheads: 1,
        slots: Vec::new(),
        nslots: 0,
        lists: vec![],
        lits: [0; 3],
        st: Stat::default(),
    });
    unsafe {
        if !same_places() {
            limit("pair: the machine code reads at other addresses")
        }
        open_front();
        put_head(0, no_head(0));
        put_list(0, no_list(0));
        // the direct table of heads is emptied with `s.heads`
        clear(addr_of_mut!(HEAD_T) as usize, HEADP * std::mem::size_of::<HeadPlace>());
        clear(addr_of_mut!(SUCC_M) as usize, SUCCP * std::mem::size_of::<SuccPlace>());
    }
}
/// The 16 GB below the nodes. The machine code takes a cell's word for a number with a sign, so what is 2^31 or more
/// leads there. No node of the file has such a number: it is another kind of word, the program says no whatever is read,
/// and zeroes are there (they belong to the nodes' entry of `tables`, and nothing comes between). Only the audit build
/// asks about nodes of the engine, too, and it lets them be seen there (`map_engine_below`).
pub const BELOW: usize = 8 << 31;
const _: () = assert!(BELOW == E0 as usize * (std::mem::size_of::<Rec>() / NU as usize));
/// Words that are no levels and no names, others in every entry.
fn no_head(i: u32) -> Head {
    let mut h = Head([1 << 31 | i; 32]);
    h.0[24] = 0;
    h.0[31] = 0;
    h
}
/// The same for a list: no other list has these words, no head has them, and no operation gives them (`no_level`).
fn no_list(ls: u32) -> [u32; 8] {
    std::array::from_fn(|j| 1 << 31 | 1 << 29 | ls << 3 | j as u32)
}
unsafe fn put_list(ls: u32, e: [u32; 8]) {
    // each list has a place of its own in the rows; one that had none could not be told from another
    if ls >> ROW_L != 0 {
        limit("too many lists of levels")
    }
    for (j, x) in e.into_iter().enumerate() {
        #[cfg(audit)]
        super::audit::no_level_word(x, (1, ls << 3 | j as u32));
        *WIN.add((row_list(j as u32) + ls) as usize) = x
    }
}
unsafe fn put_head(i: u32, h: Head) {
    HEADS.0[i as usize] = h;
    put_head_win(i)
}
/// The rows of the record of head i, which stands in `HEADS`.
unsafe fn put_head_win(i: u32) {
    let h = &*(addr_of!(HEADS) as *const Head).add(i as usize);
    for q in 0..24 {
        #[cfg(audit)]
        super::audit::no_level_word(h.0[q as usize], (0, i));
        *WIN.add((row_head(q) + i) as usize) = h.0[q as usize]
    }
}
/// The words of the programs.
#[inline(always)]
pub fn code() -> *mut u32 {
    addr_of_mut!(CODE) as *mut u32
}
#[inline(always)]
pub fn head_of(n: u32) -> &'static Head {
    // the head of a spine with a td is a CONST that `see_const` has met
    unsafe { &(*addr_of!(HEADS)).0[(*stamp(nd(n).head) & ((1 << HEADB) - 1)) as usize] }
}

// ------------------------------------------------------------------------------------------------- tables filled while
// nodes come in
impl Kernel {
    /// n is a CONST of the file with levels: its list, and, when the constant is visible, the levels by slot. A head
    /// that has no room is left out, and who reads it can tell: its stamp is 0. Every list has its place.
    #[inline(never)]
    pub(super) fn see_const(&mut self, n: u32) {
        let (name, ls) = (nd(n).a, nd(n).b);
        let (mut up, mut key) = (0, 0);
        if nd(n).c != 0 {
            up = inf(name).up;
            key = (up as u64) << 32 | ls as u64;
            let e = unsafe { &*(addr_of_mut!(HEAD_T) as *mut HeadPlace).add(head_place(key)) };
            if e.key == key && e.head != 0 {
                // the list of this head was put before the head was entered (`see_const_slow`): no test of `s.lists`
                unsafe { *stamp(n) = e.head };
                return;
            }
        }
        self.see_const_slow(n, ls, up, key);
    }
    /// The rare part of `see_const`: the list, the map of heads, a new head.
    #[inline(never)]
    fn see_const_slow(&mut self, n: u32, ls: u32, up: u32, key: u64) {
        let s = st();
        if ls as usize >= s.lists.len() {
            s.lists.resize(ls as usize * 2 + 64, false)
        }
        if !s.lists[ls as usize] {
            let mut e = no_list(ls);
            for (i, x) in e.iter_mut().enumerate() {
                // levels stand here in normal form, as everywhere in `pair`: equal levels nearly always have equal
                // numbers. The list is asked for anew each time: `canon` may make lists, and the pool moves then
                let Some(&l) = self.lv.list(ls).get(i) else { break };
                let l = self.lv.canon(l);
                if l < NOLEVEL {
                    *x = l
                }
            }
            unsafe { put_list(ls, e) }
            s.lists[ls as usize] = true;
        }
        if nd(n).c == 0 {
            return;
        }
        let id = match s.heads.get(&(up, ls)) {
            Some(&i) => i,
            None => {
                let i = self.add_head(up, ls);
                s.heads.insert((up, ls), i);
                i
            }
        };
        if id != 0 {
            let e = unsafe { &mut *(addr_of_mut!(HEAD_T) as *mut HeadPlace).add(head_place(key)) };
            e.key = key;
            e.head = id;
        }
        // 0: no stamp. A program finds no level for such a constant (`HEADS[0]` has no name in any slot), `pair_sub`
        // makes the substitution
        unsafe { *stamp(n) = id }
    }
    fn add_head(&mut self, up: u32, ls: u32) -> u32 {
        let s = st();
        let id = s.nheads;
        if id >> HEADB != 0 {
            return 0;
        }
        // the record is written where it stands (`HEADS`), then its rows
        let h = unsafe { &mut *(addr_of_mut!(HEADS) as *mut Head).add(id as usize) };
        *h = no_head(id);
        let n = self.lv.params(up).len().min(self.lv.list(ls).len());
        for i in 0..n {
            // both lists asked for anew: `canon` and `mk` below may make levels and lists
            let (p, l) = (self.lv.params(up)[i], self.lv.list(ls)[i]);
            // a slot for each name, the same in every list that has room for it there; the name's number finds it
            if p as usize >= s.slots.len() {
                longer(&mut s.slots, p as usize + 1)
            }
            // p < s.slots.len(): `longer` above
            let mut v = unsafe { *s.slots.get_unchecked(p as usize) };
            if v == 0 {
                s.nslots += 1;
                v = s.nslots;
                unsafe { *s.slots.get_unchecked_mut(p as usize) = v };
            }
            let mut q = (v - 1) as usize & 7;
            for _ in 0..8 {
                if h.0[8 + q] >> 31 != 0 {
                    let l = self.lv.canon(l);
                    // canon(mk(Succ(l))) is the same number for the same l: the memo saves the intern and the canon
                    let sp = unsafe {
                        &mut *(addr_of_mut!(SUCC_M) as *mut SuccPlace)
                            .add(_mm_crc32_u32(0, l) as usize & (SUCCP - 1))
                    };
                    let su = if sp.l == l && sp.su != 0 {
                        sp.su
                    } else {
                        let su = self.lv.mk(LNode::Succ(l));
                        let su = self.lv.canon(su);
                        sp.l = l;
                        sp.su = su;
                        su
                    };
                    if l >= NOLEVEL || su >= NOLEVEL {
                        return 0;
                    }
                    h.0[q] = l;
                    h.0[8 + q] = p;
                    h.0[16 + q] = su;
                    break;
                }
                q = (q + 1) & 7;
            }
        }
        h.0[24] = self.lv.sub(up, ls);
        unsafe { put_head_win(id) }
        s.nheads += 1;
        id
    }
    /// The substitution of a head: `Levels::sub(its parameters, its levels)`. n: a CONST of the file with td != 0, once
    /// `pair_block` has seen it.
    #[inline(always)]
    pub fn pair_sub(&mut self, n: u32) -> u32 {
        debug_assert!(nd(n).tag == CONST && nd(n).c != 0);
        // 0: `see_const` left none
        if unsafe { *stamp(n) } == 0 {
            return self.sub_of(n);
        }
        head_of(n).0[24]
    }
    #[inline(never)]
    fn sub_of(&mut self, n: u32) -> u32 {
        let r = nd(n);
        if r.b == 0 {
            0
        } else {
            self.lv.sub(inf(r.a).up, r.b)
        }
    }
}

// ------------------------------------------------------------------------------------------------- the run
/// A word of a node's record, where nobody knows yet whether it is a node: what a cell holds may be a number of another
/// kind until all equalities of the program hold. Any 32 bits can be read (`NODES`, `MEMOS` behind it), as the machine
/// code does; a reference to a record needs a node.
#[inline(always)]
unsafe fn word_of(n: u32, i: usize) -> u32 {
    *(rec(n) as *const u32).add(i)
}
const A: usize = 2;
const B: usize = 3;
const _: () = assert!(
    std::mem::offset_of!(Rec, a) == 4 * A
        && std::mem::offset_of!(Rec, b) == 4 * B
        && std::mem::offset_of!(Rec, tag) == 28
);
/// What the pair `key` = (domain << 32 | type of the argument) says about the spine f and the argument x. True: equal.
/// False: not known.
#[inline(always)]
pub unsafe fn settle(k: &mut Kernel, key: u64, f: u32, x: u32) -> bool {
    let e = *program(k, key, f, x);
    // what `pair_block` asked meanwhile belongs to other questions
    #[cfg(audit)]
    (*addr_of_mut!(super::audit::ASKED)).clear();
    let yes = run_plain(k, &e, f, x);
    #[cfg(audit)]
    {
        let hand = k.by_hand(&e, f, x);
        k.hand_check(&hand, yes, "the plain code", (key, f, x));
        twin_block(k, key, f, x, yes, &hand);
    }
    yes
}
/// A pair met for the first time gets no program: making one costs more than the one check it would settle, which the
/// walk makes then as any other. True: it was met before. Two pairs may share a place or a mark: a program is made
/// earlier or later then, no answer depends on it.
#[inline(always)]
pub unsafe fn again(key: u64) -> bool {
    // the build `tiny` makes every program at first sight: forged files whose pair occurs once must still reach it
    if TINY {
        return true;
    }
    const BITS: u32 = 22;
    static mut MET: [u32; 1 << BITS] = [0; 1 << BITS];
    let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let p = (addr_of_mut!(MET) as *mut u32).add((h >> (64 - BITS)) as usize);
    let mark = h as u32 | 1;
    if *p == mark {
        return true;
    }
    *p = mark;
    false
}
/// The machine code has stopped at the check of f and x: all terms of its program hold. What it left is done here.
#[inline(always)]
pub unsafe fn left(k: &mut Kernel, why: u64, key: u64, f: u32, x: u32) -> bool {
    let e = *place(key);
    if e.kind & 255 == SMALL {
        small_levels(k, &e, f, x)
    } else {
        rest(k, &*(e.off as usize as *const Prog), why == LIFTS)
    }
}
/// Where a key goes in a table. The upper half is the seed: the lower one would fall out, `crc32` puts the seed on top
/// of the lower half of the word before it begins.
#[inline(always)]
unsafe fn hash64(key: u64) -> usize {
    _mm_crc32_u64(key >> 32, key) as usize
}
/// The place of (up, ls) in the direct table of heads: the high bits of the key times the golden ratio, masked to
/// its places (the same mixing as `hash64`, without the shift of the key).
#[inline(always)]
fn head_place(key: u64) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - HEADP.trailing_zeros())) as usize
}
/// The place of a key in `CACHE`: a product of each half, as the front makes it for eight keys at once.
#[inline(always)]
pub unsafe fn place(key: u64) -> *mut Ent {
    let h = ((key >> 32) as u32).wrapping_mul(KEY_X).wrapping_add((key as u32).wrapping_mul(KEY_Y));
    (addr_of_mut!(CACHE.e) as *mut Ent).add((h >> (32 - CB)) as usize)
}
/// The program of a pair is made, or made again.
#[inline(always)]
pub unsafe fn program(k: &mut Kernel, key: u64, f: u32, x: u32) -> *const Ent {
    let ep = place(key);
    if (*ep).key != key {
        *ep = k.pair_compile(key, f, x);
        FRONT.moved = 1 // it took another one's place
    }
    ep
}
#[inline(always)]
unsafe fn cell(i: u32) -> u32 {
    *WIN.add(i as usize)
}
/// The word at (cell b) + o of the window.
#[inline(always)]
unsafe fn level_at(b: u16, o: u32) -> u32 {
    *WIN.add(cell(b as u32).wrapping_add(o) as usize)
}
/// The word a control of `vpshufb` brings from w.
#[inline(always)]
unsafe fn brought(w: *const u32, c: u32) -> u32 {
    if c == NO_BYTES {
        0
    } else {
        *w.add((c as u8 / 4) as usize)
    }
}
/// The plain twin of the machine code in `pair_run.rs`: one program for f and x, from the start. The audit asks it, and
/// `pair_node`.
#[inline(never)]
pub unsafe fn run_plain(k: &mut Kernel, e: &Ent, f: u32, x: u32) -> bool {
    match e.kind & 255 {
        0 => return false,
        1 => return true,
        SMALL => return small_plain(k, e, f, x),
        _ => {}
    }
    let o = &*(e.off as usize as *const Prog);
    for (i, w) in [word_of(f, A), word_of(f, B), word_of(x, A), word_of(x, B)].into_iter().enumerate() {
        *WIN.add(i) = w
    }
    for t in 1..=o.layers as usize {
        let from = &*(e.off as usize as *const [u16; 4]).sub(o.layers as usize + 1 - t);
        for (i, &c) in from.iter().enumerate() {
            let n = cell(c as u32);
            let to = WIN.add(8 * t + 2 * i);
            *to = word_of(n, A);
            *to.add(1) = word_of(n, B);
        }
    }
    if !terms_plain(o) {
        return false;
    }
    *WIN.add(C_HEAD as usize) = *stamp(nd(f).head);
    // a sort or a literal has no levels to read, and no program asks for them
    *WIN.add(C_HEAD as usize + 1) = *stamp(nd(x).head);
    rest(k, o, false)
}
unsafe fn terms_plain(o: &Prog) -> bool {
    let p = (o as *const Prog).add(1) as *const Consts;
    for i in 0..(o.s + o.k) as usize {
        let b = &*p.add(i);
        for j in 0..8 {
            let w = cell(b.at[j] as u32);
            if (if i < o.s as usize { word_of(w, 7) & SIG } else { w }) != b.is[j] {
                return false;
            }
        }
    }
    let p = p.add((o.s + o.k) as usize) as *const Pairs;
    for i in 0..(o.c + o.o) as usize {
        let b = &*p.add(i);
        for j in 0..8 {
            let (l, r) = (cell(b.l[j] as u32), cell(b.r[j] as u32));
            let same = if i < o.c as usize {
                l ^ r ^ b.is[j] == 0
            } else {
                let l = word_of(l, 7) & SIG;
                l == (word_of(r, 7) & SIG_N).wrapping_add(b.is[j]) && l != SIG_FULL
            };
            if !same {
                return false;
            }
        }
    }
    true
}
/// What is left of a program when its terms hold: the levels, then the lifted terms. The machine code comes here when a
/// level operation or a lifted term is not in its table, or when two levels differ: other numbers may be equal levels.
/// lifts: the levels hold already.
#[inline(never)]
pub unsafe fn rest(k: &mut Kernel, o: &Prog, lifts: bool) -> bool {
    if !lifts {
        let made = o.levels as usize as *const LevelOp;
        for i in 0..o.ops as usize {
            let m = &*made.add(i);
            let (x, y) = (level_at(m.bx, m.ox) ^ m.cx, level_at(m.by, m.oy) ^ m.cy & OFF);
            *WIN.add(m.to as usize) = level_op(k, x, m.cy >> 28, y)
        }
        let p = made.add(o.ops as usize) as *const Levels8;
        for i in 0..o.lv as usize {
            let b = &*p.add(i);
            for j in 0..8 {
                let l = level_at(b.l[j], b.ol[j]);
                // the right side is a place or a constant, so r is the number of a level, not of two mixed ones
                let right = *WIN.add((brought(WIN.add(C_HEAD as usize), b.r[j]) + b.or[j]) as usize);
                // (`each_equality` sets the highest bit)
                if COUNT && right != 0 && b.is[j] << 1 != 0 {
                    panic!("AUDIT: pair: an equality of levels with a constant between two places")
                }
                let r = right ^ b.is[j];
                if l != r && (is_name(b.ol[j]) || !same_level(k, l, r)) {
                    return false;
                }
            }
        }
    }
    lifted(o)
}
/// Is this the row of a slot's name? A name is the one asked for or it is not: that its number is one of a level says
/// nothing.
#[inline(always)]
fn is_name(row: u32) -> bool {
    (row_head(8)..row_head(16)).contains(&row)
}
pub const OFF: u32 = (1 << 28) - 1;
/// Different words that may be equal levels.
#[cold]
#[inline(never)]
unsafe fn same_level(k: &mut Kernel, l: u32, r: u32) -> bool {
    if l >= NOLEVEL || r >= NOLEVEL {
        return false;
    }
    #[cfg(audit)]
    (*addr_of_mut!(super::audit::ASKED)).push((l, r));
    if !k.lv.eq(l, r) {
        return false;
    }
    if COUNT {
        st().st.by_level += 1
    }
    true
}
unsafe fn small_plain(k: &mut Kernel, e: &Ent, f: u32, x: u32) -> bool {
    let o = &*(e.off as usize as *const Small);
    let args = |mut n: u32, m: u32| {
        let mut a = [0; 4];
        for i in 0..m as usize {
            a[i] = word_of(n, B);
            n = word_of(n, A)
        }
        a
    };
    let (a, b) = (args(f, e.kind >> 8 & 15), args(x, e.kind >> 12 & 15));
    for i in 0..4 {
        if brought(a.as_ptr(), o.f[i]) ^ brought(b.as_ptr(), o.x[i]) ^ o.is[i] != 0 {
            return false;
        }
    }
    small_levels(k, e, f, x)
}
/// The levels of a small program whose terms hold.
#[inline(never)]
pub unsafe fn small_levels(k: &mut Kernel, e: &Ent, f: u32, x: u32) -> bool {
    if e.kind >> 16 & 1 == 0 {
        return true;
    }
    let o = &*(e.off as usize as *const Small);
    let (hf, hx) = (head_of(f), head_of(x));
    for i in 0..8 {
        // a constant is the level of the side that has no word here; word 31 of a head is 0
        if COUNT && o.lis[i] << 1 != 0 && o.lf[i] != 31 && o.lx[i] != 31 {
            panic!("AUDIT: pair: a small program with a constant between two places")
        }
        let (l, r) = if o.lf[i] == 31 {
            (o.lis[i], hx.0[o.lx[i] as usize])
        } else {
            (hf.0[o.lf[i] as usize], hx.0[o.lx[i] as usize] ^ o.lis[i])
        };
        if l != r && (o.lf[i] / 8 == 1 || o.lx[i] / 8 == 1 || !same_level(k, l, r)) {
            return false;
        }
    }
    true
}
/// The place of a level operation in `OPS`: (level, its number | operation).
#[inline(always)]
unsafe fn op_place(key: u64) -> *mut LOp {
    let h = hash64(key);
    (addr_of_mut!(OPS) as *mut LOp).add(h >> 4 & ((1 << OPB) - 1))
}
/// Successor (1), max (2), imax (3) of levels, in the form `Levels::mk` gives them; what is no level gives no level.
#[inline(always)]
unsafe fn level_op(k: &mut Kernel, x: u32, op: u32, y: u32) -> u32 {
    let key = (x as u64) << 32 | (op << 28) as u64 ^ y as u64;
    let z = &*op_place(key);
    if z.key == key {
        z.r
    } else {
        level_op2(k, x, op, y)
    }
}
/// Not a level, and not equal to any other word of the check that runs: a check has 1,024 cells at most, the count starts
/// again after more.
unsafe fn no_level() -> u32 {
    const LAST: u32 = if TINY { 0x7ff } else { 0x3fff_ffff };
    static mut N: u32 = 0;
    N = N.wrapping_add(1);
    1 << 31 | 1 << 30 | N & LAST
}
#[cold]
#[inline(never)]
unsafe fn level_op2(k: &mut Kernel, x: u32, op: u32, y: u32) -> u32 {
    // `x` or `y` may be no level where the names of the slots do not hold: then the answer is no, whatever comes out
    // here
    if x >= NOLEVEL || y >= NOLEVEL {
        return no_level();
    }
    if COUNT {
        st().st.ops += 1
    }
    let r = k.lv.mk(match op {
        1 => LNode::Succ(x),
        2 => LNode::Max(x, y),
        _ => LNode::IMax(x, y),
    });
    let r = k.lv.canon(r);
    if r >= NOLEVEL {
        return no_level();
    }
    let key = (x as u64) << 32 | (op << 28) as u64 ^ y as u64;
    *op_place(key) = LOp { key, r, z: 0 };
    r
}
#[inline(always)]
unsafe fn lift_place(key: u64, by: u32) -> *mut (u64, u64) {
    (addr_of_mut!(LIFT) as *mut (u64, u64)).add(_mm_crc32_u64(by as u64, key) as usize & ((1 << LIFTB) - 1))
}
/// The node in one cell is the node in another one, read `by` binders further in. All terms of the program hold, so both
/// cells have nodes.
#[inline(never)]
unsafe fn lifted(o: &Prog) -> bool {
    let p = o.lifts as usize as *const Lifted;
    for i in 0..o.nlifts as usize {
        let (x, v, e) = (cell((*p.add(i)).x as u32), cell((*p.add(i)).v as u32), (*p.add(i)).by);
        if nd(v).range == 0 {
            if x != v {
                return false;
            }
            continue;
        }
        let key = (x as u64) << 32 | v as u64;
        let z = &mut *lift_place(key, e);
        if *z != (key, e as u64) {
            if !lift_eq(x, v, e) {
                return false;
            }
            if is_file(x) && is_file(v) {
                *z = (key, e as u64)
            }
        }
    }
    true
}
/// Is c the node t with its variables, all of them from d on, read `by` further in (modulo 2^32)? Two nodes of one shape are
/// the same tree, and the i-th variable of one stands where the i-th of the other does; so the answer is yes when the masks
/// are the same but for the shift. The masks are exact without F_WIDE, so other masks are a no. None: not known, the
/// trees have to be walked.
#[inline(always)]
pub unsafe fn shifted(c: u32, t: u32, by: u32, d: u32) -> Option<bool> {
    if !is_file(c) || !is_file(t) {
        return None;
    }
    let (r, s) = (nd(c), nd(t));
    if (r.flags | s.flags) & F_WIDE != 0 || d > 63 {
        return None;
    }
    let (m, k) = (s.mask, (by as i32).unsigned_abs());
    if k > 63 {
        return Some(false);
    }
    let (there, back) = if by as i32 >= 0 { (m << k, m << k >> k) } else { (m >> k, m >> k << k) };
    if there != r.mask || back != m || m & ((1 << d) - 1) != 0 {
        return Some(false);
    }
    if m == 0 {
        return Some(c == t);
    }
    // `one_shape` takes no variable: it would give one a word of its own for good, and no shape above it would match again
    if r.tag != s.tag || r.tag == BVAR {
        return Some(r.tag == s.tag);
    }
    if m.count_ones() > crate::shape::VARS || !crate::shape::one_shape(c, t, BEGUN) {
        return None;
    }
    Some(true)
}
/// Is n the term v with every loose variable raised by e (from 1)? No: no, or too much work.
///
/// The same pairs come again and again, inside one comparison and in later ones, so pairs of arguments go into `LIFT`
/// when their comparison begins. Inside the comparison that is right: it says yes only when every pair holds. When it
/// ends with no, what it wrote is taken out again.
#[inline(never)]
unsafe fn lift_eq(n: u32, v: u32, e: u32) -> bool {
    if COUNT {
        st().st.lifts += 1
    }
    if let Some(yes) = shifted(n, v, e, 0) {
        return yes;
    }
    let mut made = Made { slots: [std::mem::MaybeUninit::uninit(); 128], n: 0 };
    // nodes of the engine die, and their numbers are given out again: nothing is kept of them. Below a node of the file
    // there are none
    let ok = if is_file(n) && is_file(v) {
        lift_go::<true>(n, v, e, &mut made)
    } else {
        lift_go::<false>(n, v, e, &mut made)
    };
    if !ok {
        for i in 0..made.n {
            LIFT.0[made.slots[i].assume_init() as usize].0 = 0
        }
    }
    ok
}
/// The places in `LIFT` that a comparison wrote.
struct Made {
    slots: [std::mem::MaybeUninit<u32>; 128],
    n: usize,
}
#[inline(always)]
unsafe fn lift_go<const KEEP: bool>(mut n: u32, mut v: u32, e: u32, made: &mut Made) -> bool {
    // pairs that are left, each with the binders above it; the pair at hand is n, v, d
    let mut stack = [std::mem::MaybeUninit::<(u32, u32, u32)>::uninit(); 256];
    let (mut sp, mut left, mut d) = (0usize, 2000u32, 0u32);
    // a pair whose v has nothing loose here is decided by its ids
    macro_rules! put {
        ($n:expr, $v:expr, $d:expr) => {
            if nd($v).range as u32 <= $d {
                if $n != $v {
                    return false;
                }
            } else {
                stack[sp].write(($n, $v, $d));
                sp += 1
            }
        };
    }
    loop {
        let (p, q) = (nd(n), nd(v));
        if q.range as u32 <= d {
            if n != v {
                return false;
            }
        } else {
            if left == 0 || sp + 4 > 256 || p.tag != q.tag || q.range == RANGE_MAX || p.range == RANGE_MAX {
                return false;
            }
            left -= 1;
            match q.tag {
                BVAR => {
                    if p.a != q.a + e {
                        return false;
                    }
                }
                APP => {
                    put!(p.b, q.b, d);
                    n = p.a;
                    v = q.a;
                    continue;
                }
                LAM | PI => {
                    put!(p.b, q.b, d + 1);
                    n = p.a;
                    v = q.a;
                    continue;
                }
                LET => {
                    put!(p.c, q.c, d + 1);
                    put!(p.b, q.b, d);
                    n = p.a;
                    v = q.a;
                    continue;
                }
                PROJ => {
                    if p.a != q.a || p.b != q.b {
                        return false;
                    }
                    n = p.c;
                    v = q.c;
                    continue;
                }
                _ => return false,
            }
        }
        loop {
            if sp == 0 {
                return true;
            }
            sp -= 1;
            (n, v, d) = stack[sp].assume_init();
            if !KEEP || nd(v).tag == BVAR {
                break;
            }
            let (key, how) = ((n as u64) << 32 | v as u64, (d as u64) << 32 | e as u64);
            let i = _mm_crc32_u64(how, key) as usize & ((1 << LIFTB) - 1);
            let z = &mut LIFT.0[i];
            if z.0 == key && z.1 == how {
                continue;
            }
            if made.n < 128 {
                *z = (key, how);
                made.slots[made.n].write(i as u32);
                made.n += 1;
            }
            break;
        }
    }
}
/// The question that the plain code answered with `yes`, asked of the machine code: it goes through one node made for
/// that, `f x` with the domain and the type of `key` as td. So the judge's wrong questions, for which the file has no
/// node, reach every shape of a program there, too.
#[cfg(audit)]
unsafe fn machine(k: &mut Kernel, key: u64, f: u32, x: u32) -> Option<bool> {
    let id = |i: u32| id_of(number_of(E0) * 2 - 8 + i); // behind every node of the engine
    let node = |i: u32| &mut *rec(id(i));
    *node(1) = Rec { tag: PI, a: (key >> 32) as u32, ..Default::default() };
    *node(2) = Rec { c: id(1), ..*nd(f) };
    // a sort or a literal has no head whose levels are kept, and no td: these pairs are for the plain code alone in a run
    let bare = nd(x).tag != APP && nd(x).tag != CONST;
    let (tag, head) = if bare { (APP, 0) } else { (nd(x).tag, nd(x).head) };
    *node(3) = Rec { c: key as u32, tag, head, flags: F_TD | F_OK, ..*nd(x) };
    *node(4) = Rec { tag: APP, a: id(2), b: id(3), c: 1, ..Default::default() };
    let why = lke_pair_block(rec(id(5)), -32, std::ptr::null_mut()) as u64 & 7;
    // the front of the run that is at work outside is gone
    FRONT.moved = 1;
    match why {
        END => Some(node(4).flags & F_ARG != 0),
        MISS => None,
        OTHER => limit("AUDIT: pair: the machine code does not settle an application"),
        why => Some(left(k, why, key, f, x)),
    }
}
#[cfg(audit)]
unsafe fn twin_block(k: &mut Kernel, key: u64, f: u32, x: u32, yes: bool, hand: &super::audit::Hand) {
    if key as u32 & 3 != 0 {
        return;
    }
    let e = &mut *place(key);
    let mine = *e;
    let general = mine.kind & 255 == GENERAL;
    let brought = if general { 8 * ((*(mine.off as usize as *const Prog)).layers as usize + 1) } else { 0 };
    // the heads' numbers have their cells in layer 0, and only a program that reads levels has them there
    let places = || (0..brought).filter(|i| i / 8 != 0 || i % 8 < 4).map(|i| WIN.add(i));
    let cells = || places().map(|p| *p).collect::<Vec<_>>();
    let by_plain = cells();
    // plain's words do not stay for the machine code: what it forgets to read is another word then. Cell `C_ZERO` is 0 for all
    if general {
        (0..CEND).filter(|&i| i != C_ZERO as usize).for_each(|i| *WIN.add(i) = 1 << 31 | 1 << 28 | i as u32)
    }
    let said = machine(k, key, f, x);
    k.hand_check(hand, said == Some(true), "the machine code", (key, f, x));
    if said != Some(yes) {
        limit(&format!("AUDIT: pair: the machine code says {said:?}, the plain code {yes}: key {key:x} f {f} x {x}"))
    }
    let by_machine = cells();
    if by_plain != by_machine {
        // A word that is no node may be the number of a node that `machine` makes: the plain code has read there what the
        // question before this one left. So it is asked again, with the same nodes in their places and its own words in the
        // cells: a cell that it does not write is compared as before.
        places().zip(&by_plain).for_each(|(p, w)| *p = *w);
        let again = run_plain(k, &mine, f, x);
        if again != yes || by_machine != cells() {
            limit(&format!("AUDIT: pair: the machine code brings other words: key {key:x} f {f} x {x}"))
        }
    }
    // Another key's program lies at the same place, one that says yes to everything: the machine code must not take it.
    // No file shows that: in what is well typed the answer to every question would be yes anyway.
    for other in [key ^ 1, key ^ 1 << 32, key ^ 1 << 63] {
        *e = Ent { key: other, run: LKE_PAIR_WAYS[0], off: 0, kind: 1 };
        if machine(k, key, f, x).is_some() {
            limit("AUDIT: pair: the machine code takes the program of another key")
        }
    }
    *e = mine;
    if yes && mine.kind & 255 >= GENERAL && mine.kind >> 31 == 0 {
        e.kind |= 1 << 31;
        each_equality(k, key, f, x)
    }
    if !general || !yes {
        return;
    }
    // The same for the results of level operations and for lifted terms that are kept: what stands for another one there
    // is as good as nothing, and something else is there afterwards.
    let o = &*(mine.off as usize as *const Prog);
    if o.ops != 0 {
        let m = &*(o.levels as usize as *const LevelOp);
        let op = (((level_at(m.bx, m.ox) ^ m.cx) as u64) << 32) | (level_at(m.by, m.oy) ^ m.cy) as u64;
        let z = &mut *op_place(op);
        let mine = *z;
        for other in [0, op ^ 1, op ^ 1 << 32, op ^ 1 << 63] {
            *z = LOp { key: other, r: 0, z: 0 };
            if machine(k, key, f, x) != Some(true) || z.key == other {
                limit("AUDIT: pair: the machine code takes the result of another level operation")
            }
        }
        *z = mine;
    }
    for i in 0..o.nlifts as usize {
        let m = &*(o.lifts as usize as *const Lifted).add(i);
        let (x1, v) = (cell(m.x as u32), cell(m.v as u32));
        let key1 = (x1 as u64) << 32 | v as u64;
        if nd(v).range == 0 || !is_file(x1) || !is_file(v) {
            continue;
        }
        let z = &mut *lift_place(key1, m.by);
        for other in [(0, 0), (key1 ^ 1, m.by as u64), (key1 ^ 1 << 32, m.by as u64), (key1, m.by as u64 + 1)] {
            *z = other;
            if machine(k, key, f, x) != Some(true) || *z == other {
                limit("AUDIT: pair: the machine code takes another lifted term")
            }
        }
    }
}
/// A program that said yes, once for each program: every one of its equalities is made wrong, one at a time, and the
/// answer must be no. So none is left out, whatever way the machine code takes through the blocks.
#[cfg(audit)]
unsafe fn each_equality(k: &mut Kernel, key: u64, f: u32, x: u32) {
    let e = *place(key);
    let mut words: Vec<*mut u32> = vec![];
    if e.kind & 255 == SMALL {
        let o = &mut *(e.off as usize as *mut Small);
        if e.kind >> 8 & 255 != 0 {
            words.extend(o.is.iter_mut().map(|w| w as *mut u32))
        }
        if e.kind >> 16 & 1 != 0 {
            words.extend(o.lis.iter_mut().map(|w| w as *mut u32))
        }
    } else {
        let o = &*(e.off as usize as *const Prog);
        let mut p = (o as *const Prog).add(1) as *mut u32;
        for (n, before, size) in [(o.s + o.k, 4, 12), (o.c + o.o, 8, 16)] {
            for _ in 0..n {
                words.extend((0..8).map(|j| p.add(before + j)));
                p = p.add(size)
            }
        }
        let p = (o.levels as usize as *mut LevelOp).add(o.ops as usize) as *mut Levels8;
        for i in 0..o.lv as usize {
            words.extend((*p.add(i)).is.iter_mut().map(|w| w as *mut u32))
        }
        for i in 0..o.nlifts as usize {
            let z = &mut *(o.lifts as usize as *mut Lifted).add(i);
            if nd(cell(z.v as u32)).range != 0 {
                words.push(&mut z.by)
            }
        }
    }
    let right = k.by_hand(&e, f, x);
    for w in words {
        *w ^= 1 << 31;
        // a level with this bit is none, and nothing is lifted so far
        let (said, plain) = (machine(k, key, f, x), run_plain(k, &e, f, x));
        let mut hand = k.by_hand(&e, f, x);
        // by hand a slot is found by its name, so with a wrong name it has no level; the run reads the place, may ask
        // about the level there, and says no for the name. So the right program's levels count, too
        hand.levels.extend(&right.levels);
        k.hand_check(&hand, false, "a program with a wrong word", (key, f, x));
        *w ^= 1 << 31;
        if said != Some(false) || plain || hand.yes == Some(true) {
            limit(&format!("AUDIT: pair: an equality is left out: key {key:x} f {f} x {x}: {said:?}, {plain}"))
        }
    }
}
/// Room for one more program; if there is none, all programs go and the table with them (condition 25).
pub fn room() -> usize {
    if st().clen + ROOM > WORDS {
        forget()
    }
    st().clen
}
#[cold]
pub fn forget() {
    unsafe {
        for e in (*addr_of_mut!(CACHE)).e.iter_mut() {
            e.key = 0
        }
        FRONT.moved = 1
    }
    st().clen = 2;
    if COUNT {
        st().st.restarts += 1
    }
}
pub static mut SC: Sc = super::compile::EMPTY;

/// The test builds: the nodes that the programs' tables keep for the whole run (gone.rs).
#[cfg(any(audit, tiny))]
#[allow(static_mut_refs)]
pub fn nodes_that_stay(one: &mut dyn FnMut(&'static str, u32)) {
    let mut two = |whose, key: u64| {
        one(whose, key as u32);
        one(whose, (key >> 32) as u32)
    };
    unsafe {
        CACHE.e.iter().for_each(|e| two("the programs of pairs", e.key));
        LIFT.0.iter().for_each(|z| two("lifted terms", z.0));
        BV.0.iter().for_each(|&n| two("the file's variables", n as u64));
        super::one::PROG.0.iter().for_each(|p| two("the programs of domains", p[0] as u64));
        super::one::memos().for_each(|(whose, key)| two(whose, key))
    }
}
