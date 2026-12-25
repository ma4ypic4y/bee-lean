//! From a pair (domain A, type B) to the program that says when they are equal.
//!
//! A is read under the spine of the function (side 0: its variable j is argument j from the end, its level parameters
//! those of the head), B under the spine of the argument (side 1); or the type of the argument is a sort whose level
//! stands as it is (side 2). The walk goes through both terms at once. Where both show the same structure it goes down;
//! where one shows a variable, the argument in that variable's cell must match what the other side shows (`matchp`).
//! Everything it asks for is written down as an equality: of the node's kind in a cell (`sig`), of a cell and a
//! constant (`put`), of two cells (`eq`), of two levels (`leq`). What it cannot write down ends in `stop`: no program,
//! no answer.
//!
//! **Layers.** A visit goes to the first layer behind the one that brings its cell in which there is a place. The spines
//! of f and x come first: how long they are is known (`range`), and what is inside waits for them.
use super::code::*;
use super::dom::{LEVEL, LITERAL};
use super::run::*;
use crate::heap::*;
use crate::kernel::*;
use crate::level::LNode;
use std::arch::x86_64::*;

/// So many equalities of each sort at most.
const MAXC: usize = 496;
const MAXS: usize = 160;
const MAXO: usize = 32;
const MAXL: usize = 120;
const MSP: usize = 256;
/// Steps of the compiler for one program.
const WORK: u32 = 10_000;
/// The compiler's memos, powers of two.
const LM: usize = if TINY { 2 } else { 32 };
const CM: usize = if TINY { 2 } else { 64 };
const WM: usize = if TINY { 2 } else { 64 };
const PMEM: usize = if TINY { 2 } else { 128 };
const TM: usize = if TINY { 1 } else { 16 };
/// The number of a program in the memos' keys has this many bits (19 is the room there is); then they are emptied.
const GENB: u32 = if TINY { 3 } else { 19 };
const fn blocks(n: usize) -> usize {
    (n + 7) / 8
}
/// Words of the largest program, with some to spare for places.
const _: () = assert!(
    2 * LAYERS
        + 12
        + 12 * (blocks(MAXC) * 2)
        + 16 * (blocks(MAXC) + blocks(MAXS))
        + 6 * MAXO
        + 36 * blocks(MAXL)
        + 2 * MAXS
        + 8
        <= ROOM
);
/// Where an equality finds a level (or a parameter's name): bits 0 to 31 its row in the window, 32 to 47 the cell with
/// the number to add; or, with bit 63, the level itself.
type Lw = u64;
const ZERO: Lw = (C_ZERO as u64) << 32;
/// This level, or this name.
#[inline(always)]
const fn lw_is(l: u32) -> Lw {
    1 << 63 | ZERO | l as u64
}
/// The word in cell z.
#[inline(always)]
const fn lw_cell(z: u32) -> Lw {
    ZERO | z as u64
}
/// Word q of the record of a side's head.
#[inline(always)]
const fn lw_head(side: u32, q: u32) -> Lw {
    ((C_HEAD + side) as u64) << 32 | row_head(q) as u64
}
/// Words further on in a head's record: the parameter's name, the successor.
const TO_NAME: Lw = 8 << ROW_H;
const TO_SUCC: Lw = 16 << ROW_H;
/// Level j of the list whose number is in cell z.
#[inline(always)]
const fn lw_list(j: u32, z: u32) -> Lw {
    (z as u64) << 32 | row_list(j) as u64
}
/// The cell, the row, and the constant to put on.
#[inline(always)]
fn parts(w: Lw) -> (u16, u32, u32) {
    let c = (w >> 32) as u16;
    if w >> 63 != 0 {
        (c, C_ZERO, w as u32)
    } else {
        (c, w as u32, 0)
    }
}
const S_LIMIT: u32 = 1;
const S_ARITY: u32 = 2;
const S_HEAD: u32 = 3;
const S_LEVEL: u32 = 4;
const S_ETA: u32 = 5;
const S_LOCAL: u32 = 6;
const S_OUTER: u32 = 7;
const S_PAT: u32 = 8;
const S_MODE: u32 = 9;
const S_LIT: u32 = 10;
const S_PROJ: u32 = 11;
const S_KIND: u32 = 12;
/// Slot q of a side's head was not asked for in this program: whoever gets a yes puts down the test of its name.
#[inline(always)]
fn first_time(side: u32, q: u32) -> bool {
    let bit = 1 << (8 * side + q);
    let s = sc();
    let first = s.named & bit == 0;
    s.named |= bit;
    first
}
/// The bytes that bring the number of the head's record in cell c, or none for a constant. A place on the right is never
/// in a list (`leq`): the makers of a word are `lw_is` and `lw_cell` (C_ZERO), `lw_head` (C_HEAD, C_HEAD + 1), and
/// `lw_list`, which only `matchp` puts on the left.
#[inline(always)]
fn right_bytes(c: u16) -> u32 {
    debug_assert!(c as u32 >= C_HEAD && c as u32 <= C_ZERO);
    if c as u32 == C_ZERO {
        NO_BYTES
    } else {
        word_bytes(c as u32 - C_HEAD)
    }
}

/// What a level is, by its number, for ever: a level never changes and none is taken back (`level.rs` only adds). The
/// whole number is the key.
#[repr(C)]
#[derive(Clone, Copy)]
struct LvEnt {
    key: u32, // the level's number; `!0` when empty
    /// The parameter this level is, or is the successor of; LV_CONST: no parameter occurs in it; LV_OP: anything else.
    p: u32,
    /// LV_CONST: the word for its normal form. A parameter: what its slot's word has added, 0 or `TO_SUCC`.
    w: Lw,
}
const LV_CONST: u32 = !0;
const LV_OP: u32 = !0 - 1;
const LVN: usize = if TINY { 2 } else { 1024 };
static mut LVT: Al<[LvEnt; LVN]> = Al([LvEnt { key: !0, p: LV_OP, w: 0 }; LVN]);
#[inline(always)]
fn lv_ent(l: u32) -> &'static mut LvEnt {
    unsafe { &mut *(std::ptr::addr_of_mut!(LVT) as *mut LvEnt).add(l as usize & (LVN - 1)) }
}

/// What the compiler works with; one of it, kept from one program to the next. The equalities stand in arrays as the
/// blocks of a program have them (`Consts`, `Pairs`, `Levels8`), so eight of them are copied at once; there is room
/// behind the last one to fill up its block.
#[repr(C, align(32))]
pub struct Sc {
    // All that is 0 when a program begins, side by side: `ZEROES` bytes from `ns` on. How many equalities of each sort
    // there are,
    ns: usize,
    nk: usize,
    n: usize,
    no: usize,
    nl: usize,
    nops: usize,
    nlifts: usize,
    ntm: usize,
    vv: u64,          // pairs of variables below 8 that are compared
    hrec: [usize; 2], // the heads' records, found at the first need
    named: u32,       // bit 8 * side + q: this program tests the name in slot q of the side's head
    stop: u32,
    /// Steps of the compiler: levels and terms share subterms, a walk through them need not end soon.
    work: u32,
    inner: bool, // there are visits besides those of the two spines
    pad: [u64; 3],
    sc: [u16; MAXC + 16], // the node in a cell has this kind and number of arguments
    sv: [u32; MAXC + 16],
    kc: [u16; MAXC + 16], // a cell has this word
    kv: [u32; MAXC + 16],
    cl: [u16; MAXC + 16], // two cells have one word
    cr: [u16; MAXC + 16],
    ol: [u16; MAXO + 16], // the node in a cell has the arguments of the node in another one and so many more
    or: [u16; MAXO + 16],
    oi: [u32; MAXO + 16],
    ll: [u16; MAXL + 16], // equalities of levels
    lo: [u32; MAXL + 16],
    rb: [u32; MAXL + 16],
    ro: [u32; MAXL + 16],
    li: [u32; MAXL + 16],
    ops: [(Lw, Lw, u32); MAXO], // operations on levels: their words; which one: 1 successor, 2 max, 3 imax
    lifts: [Lifted; MAXS + 4],
    /// The layers: the cells they read; how many of its 8 cells each has given out (8: it is full). Behind the last layer
    /// stands NO_LAYER.
    from: [[u16; 4]; LAYERS + 16],
    free: [u8; FREE],
    ps: [(u32, u32, u32); 256],
    ms: [(u32, u32, u32); MSP],
    /// For `spine_args`: `matchp`'s d, how many variables its side has, the low half of a key of `pmem` for e = 0.
    sd: u32,
    slim: u32,
    slow: u64,
    lm: [(u64, u64); LM],     // pairs of levels: both levels, program and sides
    cm: [(u64, Lw); CM],      // where the result of an operation is: level, side and program
    wm: [(u64, u64); WM],     // pairs met in this program: both terms, depth and program
    pmem: [(u64, u32); PMEM], // patterns met: node, side, depths and program; the cell
    tm: [(u64, u32); TM],
    head: [u32; 2], // a node whose spine has the head, for the levels by slot
    s1: u32,        // 1, or 2: B's levels stand as they are
    /// Arguments of f and of x, from the end: how many there are cells for.
    da: u32,
    db: u32,
    gen: u32,
}
const ZEROES: usize = 128;
const _: () = assert!(std::mem::offset_of!(Sc, ns) == 0 && std::mem::offset_of!(Sc, pad) + 24 == ZEROES);
const FREE: usize = 160;
const NO_LAYER: u8 = 0x80;
const FULL: u8 = 8;
const _: () = assert!(LAYERS + 1 + 32 <= FREE && LAYERS >= 96 && LAYERS < 127);
/// The first layer from t on (t is at most LAYERS + 1) that has a place, or the one behind the last.
#[inline(always)]
fn layer_with_place(mut t: usize) -> usize {
    loop {
        debug_assert!(t + 32 <= FREE);
        // 32 full layers in a row end below LAYERS: the next 32 are there, too
        let full = unsafe {
            let v = _mm256_loadu_si256(sc().free.as_ptr().add(t) as *const __m256i);
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_set1_epi8(FULL as i8))) as u32
        };
        if full != !0 {
            return t + (!full).trailing_zeros() as usize;
        }
        t += 32
    }
}
/// The last layer in use. A visit goes at most one layer behind the last one, so there is no gap.
#[inline(always)]
fn last_layer() -> usize {
    let mut t = 1;
    loop {
        debug_assert!(t + 32 <= FREE);
        let none = unsafe {
            let v = _mm256_loadu_si256(sc().free.as_ptr().add(t) as *const __m256i);
            // 0 or NO_LAYER, which has a sign
            _mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_set1_epi8(1), v)) as u32
        };
        if none != 0 {
            return t + none.trailing_zeros() as usize - 1;
        }
        t += 32
    }
}
/// The one there is. At a fixed address: no register is needed for it.
#[inline(always)]
fn sc() -> &'static mut Sc {
    unsafe { &mut *std::ptr::addr_of_mut!(SC) }
}
struct Comp<'a> {
    k: &'a mut Kernel,
}
/// r has no variable from d on that is loose, and no level parameter that would have to be read through a list: an id
/// says what it is.
#[inline(always)]
fn fixed(r: &Rec, d: u32, side: u32) -> bool {
    r.range as u32 <= d && (side == 2 || r.flags & F_LP == 0)
}
#[inline(always)]
fn lnode(k: &Kernel, l: u32) -> (u32, u32, u32) {
    match k.lv.get(l) {
        LNode::Zero => (0, 0, 0),
        LNode::Succ(a) => (1, a, 0),
        LNode::Max(a, b) => (2, a, b),
        LNode::IMax(a, b) => (3, a, b),
        LNode::Param(p) => (4, p, 0),
    }
}
impl<'a> Comp<'a> {
    /// The node in cell c is taken apart: the cell its word `a` goes to; `b` goes to the next one.
    #[inline(always)]
    fn visit(&mut self, c: u32) -> u32 {
        let s = sc();
        s.inner = true;
        let mut t = c as usize / 8 + 1;
        unsafe {
            let mut f = *s.free.get_unchecked(t);
            if f & (FULL | NO_LAYER) != 0 {
                t = layer_with_place(t);
                if t > LAYERS {
                    s.stop = S_LIMIT;
                    return C_ZERO;
                }
                f = *s.free.get_unchecked(t)
            }
            let z = 8 * t + f as usize;
            *s.free.get_unchecked_mut(t) = f + 2;
            *(s.from.as_mut_ptr() as *mut u16).byte_add(z) = c as u16;
            z as u32
        }
    }
    /// The last `da` arguments of f and `db` of x: their visits come before all others, so the places are known. Layer
    /// 0 has both sides; behind it f has the first place, and x the next one that is left. Sets all of `free`; `from`
    /// is empty before.
    fn spines(&mut self, da: u32, db: u32) {
        let s = sc();
        if da > 64 || db > 64 {
            s.stop = S_LIMIT;
            return;
        }
        s.da = da;
        s.db = db;
        // layers below `both` have two visits, below `all` one: at most 63 of them
        let (both, all) = (da.min(db).max(1) as usize, da.max(db).max(1) as usize);
        unsafe {
            let (b, a) = (_mm256_set1_epi8(both as i8), _mm256_set1_epi8(all as i8));
            for i in 0..2 {
                let t = *(LAYER_NO.0.as_ptr().add(32 * i) as *const __m256i);
                // -1 for each of the two; a visit takes two cells
                let n = _mm256_add_epi8(_mm256_cmpgt_epi8(b, t), _mm256_cmpgt_epi8(a, t));
                let n = _mm256_sub_epi8(_mm256_setzero_si256(), _mm256_add_epi8(n, n));
                _mm256_storeu_si256(s.free.as_mut_ptr().add(32 * i) as *mut __m256i, n)
            }
            *(s.free.as_mut_ptr().add(64) as *mut [u8; 64]) = *(NONE_USED.as_ptr().add(64) as *const [u8; 64]);
            // Eight layers at a time, more are rare. What is too much of the first piece the second one writes over (both
            // is at least 1), and what is too much of that the empty ones (all is at least both).
            let from = s.from.as_mut_ptr();
            let put = |to: usize, a: &[[u16; 4]; SPINE], n: usize| {
                let mut i = 0;
                loop {
                    *(from.add(to + i) as *mut [[u16; 4]; 8]) = *(a.as_ptr().add(to + i) as *const [[u16; 4]; 8]);
                    i += 8;
                    if i >= n {
                        break;
                    }
                }
            };
            put(1, &FROM_BOTH, both - 1);
            put(both, &FROM_ONE, all - both);
            *(from.add(all) as *mut [[u16; 4]; 8]) = [[C_ZERO as u16; 4]; 8];
            // x goes on from the second place at first
            if da < db && both < all {
                (*from.add(both))[0] = 8 * both as u16 - 6
            }
        }
    }
    /// The cell of variable j of a side.
    #[inline(always)]
    fn cell(&mut self, side: u32, j: u32) -> u32 {
        let s = sc();
        // no variable of A or B is higher than their `range` says
        if j >= if side == 0 { s.da } else { s.db } {
            s.stop = S_LIMIT;
            return C_ZERO;
        }
        8 * j + 1 + if side == 0 || j != 0 && j >= s.da { 0 } else { 2 }
    }
    /// Two cells must hold the same word.
    #[inline(always)]
    fn cmp(&mut self, l: u32, r: u32) {
        if sc().n >= MAXC {
            sc().stop = S_LIMIT;
            return;
        }
        self.eq(l, r)
    }
    /// The same where `matchp` has made sure that there is room.
    #[inline(always)]
    fn eq(&mut self, l: u32, r: u32) {
        let s = sc();
        debug_assert!(s.n < MAXC);
        unsafe {
            *s.cl.get_unchecked_mut(s.n) = l as u16;
            *s.cr.get_unchecked_mut(s.n) = r as u16;
        }
        s.n += 1;
    }
    /// Cell c must hold the word v.
    #[inline(always)]
    fn put(&mut self, c: u32, v: u32) {
        let s = sc();
        debug_assert!(s.nk < MAXC);
        unsafe {
            *s.kc.get_unchecked_mut(s.nk) = c as u16;
            *s.kv.get_unchecked_mut(s.nk) = v;
        }
        s.nk += 1;
    }
    /// The node in cell c must be of this kind, with so many arguments.
    #[inline(always)]
    fn sig(&mut self, c: u32, tag: u8, nargs: u32) {
        let s = sc();
        debug_assert!(s.ns < MAXC);
        unsafe {
            *s.sc.get_unchecked_mut(s.ns) = c as u16;
            *s.sv.get_unchecked_mut(s.ns) = tag as u32 | nargs << 16;
        }
        s.ns += 1;
    }

    // --------------------------------------------------------------------------------------------- levels
    /// Two places must hold equal levels; or l is the name of a slot and r the one that belongs there. At most one is
    /// in a list, and then it is l. A constant has no place, so it always stands on the right: where the words differ,
    /// `rest` takes the left word and the constant for the numbers of two levels (0 and their difference are none).
    #[inline(always)]
    fn leq(&mut self, l: Lw, r: Lw) {
        let (l, r) = if l >> 63 != 0 { (r, l) } else { (l, r) };
        let s = sc();
        if l >> 63 != 0 {
            s.stop = S_LEVEL;
            return;
        }
        let i = s.nl;
        if i >= MAXL {
            s.stop = S_LIMIT;
            return;
        }
        let ((c, row, k), (c2, row2, k2)) = (parts(l), parts(r));
        s.ll[i] = c;
        s.lo[i] = row;
        s.rb[i] = right_bytes(c2);
        s.ro[i] = row2;
        s.li[i] = k ^ k2;
        s.nl = i + 1;
    }
    /// Where the level of parameter p on a side stands; the program tests that the slot belongs to p, once.
    #[inline(always)]
    fn slot(&mut self, p: u32, side: u32) -> Lw {
        let q = self.slot_of(p, side);
        if q == 8 {
            sc().stop = S_LEVEL;
            return ZERO;
        }
        let w = lw_head(side, q);
        if first_time(side, q) {
            self.leq(w + TO_NAME, lw_is(p))
        }
        w
    }
    /// The first of the eight slots of a side's head that has the name p; 8: none has it.
    #[inline(always)]
    fn slot_of(&mut self, p: u32, side: u32) -> u32 {
        let h = self.head(side);
        let m = unsafe {
            let names = _mm256_load_si256(h.0.as_ptr().add(8) as *const __m256i);
            _mm256_movemask_epi8(_mm256_cmpeq_epi32(names, _mm256_set1_epi32(p as i32))) as u32
        };
        // four bits a slot; no bit at all: 32
        m.trailing_zeros() / 4
    }
    /// The record of a side's head, found at the first need of a program.
    #[inline(always)]
    fn head(&mut self, side: u32) -> &'static Head {
        let s = sc();
        // side is 0 or 1 here
        let p = unsafe { *s.hrec.get_unchecked(side as usize) };
        if p != 0 {
            return unsafe { &*(p as *const Head) };
        }
        let h = head_of(unsafe { *s.head.get_unchecked(side as usize) });
        unsafe { *s.hrec.get_unchecked_mut(side as usize) = h as *const Head as usize };
        h
    }
    /// Where level l of a side stands: a constant, a parameter's level, its successor, or the result of an operation.
    #[inline(always)]
    fn lcell(&mut self, l: u32, side: u32) -> Lw {
        let e = lv_ent(l);
        if e.key == l {
            if e.p == LV_CONST {
                return e.w;
            }
            if e.p != LV_OP && side != 2 {
                // after a stop the word means nothing, and no program comes of it
                return self.slot(e.p, side) + e.w;
            }
        }
        self.lcell_new(l, side)
    }
    /// The same for a level that is met for the first time or is an operation. Only these are steps of the compiler
    /// (`WORK`): the others end here at once.
    #[inline(never)]
    fn lcell_new(&mut self, l: u32, side: u32) -> Lw {
        let key = (l as u64) << 32 | (sc().gen << 2 | side) as u64;
        let i = (l << 1 ^ side) as usize & (CM - 1);
        if sc().cm[i].0 == key {
            return sc().cm[i].1;
        }
        if !self.go_on() {
            return ZERO;
        }
        let open = self.k.lv.has_param(l);
        if side == 2 || !open {
            // no word may stand for a level with such a number (`NOLEVEL`)
            let c = self.k.lv.canon(l);
            if c >= NOLEVEL {
                sc().stop = S_LIMIT;
                return ZERO;
            }
            if !open {
                *lv_ent(l) = LvEnt { key: l, p: LV_CONST, w: lw_is(c) }
            }
            return lw_is(c);
        }
        let (t, a, b) = lnode(self.k, l);
        let (p, w) = match (t, if t == 1 { lnode(self.k, a) } else { (0, 0, 0) }) {
            (4, _) => (a, 0),
            (1, (4, p, _)) => (p, TO_SUCC),
            _ => (LV_OP, 0),
        };
        *lv_ent(l) = LvEnt { key: l, p, w };
        if p != LV_OP {
            return self.slot(p, side) + w;
        }
        let x = self.lcell(a, side);
        let y = if t == 1 { lw_is(0) } else { self.lcell(b, side) };
        let w = self.made(x, y, t);
        sc().cm[i] = (key, w);
        w
    }
    /// The cell of the result of an operation: each one is made once.
    fn made(&mut self, x: Lw, y: Lw, t: u32) -> Lw {
        let s = sc();
        for i in 0..s.nops {
            if s.ops[i] == (x, y, t) {
                return lw_cell(C_MADE + i as u32);
            }
        }
        if s.nops >= MAXO {
            s.stop = S_LIMIT;
            return ZERO;
        }
        s.ops[s.nops] = (x, y, t);
        s.nops += 1;
        lw_cell(C_MADE + s.nops as u32 - 1)
    }
    /// Level l of a side is the level in the word z.
    fn level_is(&mut self, z: Lw, l: u32, side: u32) {
        let c = self.lcell(l, side);
        self.leq(z, c)
    }
    /// One more step; false when the compiler has stopped.
    #[inline(always)]
    fn go_on(&mut self) -> bool {
        sc().work += 1;
        if sc().work > WORK && sc().stop == 0 {
            sc().stop = S_LIMIT
        }
        sc().stop == 0
    }
    /// Level l of side s against level m of side t.
    #[inline(always)]
    fn levels(&mut self, l: u32, s: u32, m: u32, t: u32) {
        // the same two levels meet at each constant of a type
        let key = ((l as u64) << 32 | m as u64, (sc().gen << 4 | s << 2 | t) as u64);
        let z = &mut sc().lm[(l ^ m << 2) as usize & (LM - 1)];
        if *z == key {
            return;
        }
        *z = key;
        self.levels_new(l, s, m, t)
    }
    fn levels_new(&mut self, l: u32, s: u32, m: u32, t: u32) {
        let (a, b) = (*lv_ent(l), *lv_ent(m));
        if a.key == l && b.key == m && s != t && t < 2 {
            if a.p < LV_OP && b.p < LV_OP {
                // two parameters, or successors: of two successors what they are the successors of is compared
                let both = a.w & b.w;
                let x = self.slot(a.p, s) + (a.w ^ both);
                let y = self.slot(b.p, t) + (b.w ^ both);
                return self.leq(x, y);
            }
            // one normal form: `eq` says so before anything else
            if a.p == LV_CONST && b.p == LV_CONST && a.w == b.w {
                return;
            }
        }
        self.levels_met(l, s, m, t)
    }
    #[inline(never)]
    fn levels_met(&mut self, l: u32, s: u32, m: u32, t: u32) {
        if !self.go_on() {
            return;
        }
        let hl = s < 2 && self.k.lv.has_param(l);
        let hm = t < 2 && self.k.lv.has_param(m);
        if !hl && !hm {
            if l != m && !self.k.lv.eq(l, m) {
                sc().stop = S_LEVEL
            }
            return;
        }
        if l == m && s == t {
            return;
        }
        if let (LNode::Succ(a), LNode::Succ(b)) = (self.k.lv.get(l), self.k.lv.get(m)) {
            return self.levels_met(a, s, b, t);
        }
        let (x, y) = (self.lcell(l, s), self.lcell(m, t));
        if x != y {
            self.leq(x, y)
        }
    }
    fn lists(&mut self, i: u32, j: u32) {
        if i == j && !self.k.lv.list_has_param(i) {
            return;
        }
        // `eq` of levels may make lists: the places stay, the pool's address does not
        let ((ox, nx), (oy, ny)) = (self.k.lv.list_place(i), self.k.lv.list_place(j));
        if nx > 8 || ny > 8 {
            sc().stop = S_LIMIT;
            return;
        }
        if nx != ny {
            sc().stop = S_LEVEL;
            return;
        }
        for q in 0..nx {
            if sc().stop != 0 {
                return;
            }
            // q is below both lengths
            let (a, b) = unsafe { (self.k.lv.level_at(ox + q), self.k.lv.level_at(oy + q)) };
            self.levels(a, 0, b, sc().s1);
        }
    }

    // --------------------------------------------------------------------------------------------- a cell against a
    // pattern
    /// The node in cell c0, a term of the context, is the pattern p0 of a side, which stands below d binders of the
    /// walk. After a stop it leaves at once: no program comes of what it has written.
    fn matchp(&mut self, c0: u32, p0: u32, side: u32, d: u32) {
        let s = sc();
        let key = (c0 as u64 | (p0 as u64) << 32, d);
        if s.tm[..s.ntm].contains(&key) {
            return;
        }
        if s.ntm < TM {
            s.tm[s.ntm] = key;
            s.ntm += 1
        }
        // How many of `cl`, `kc` and `sc` are in use: nobody else writes there while this runs (levels go to `ll`,
        // `ops`), so they are written back once, at the end.
        let (mut n, mut nk, mut ns) = (s.n, s.nk, s.ns);
        let mut msp = 0usize;
        let (mut c, mut p, mut e) = (c0, p0, 0u32);
        // The cell of variable j of this side is 8j + 1, and 2 more for j < two; there are lim of them: see `cell`.
        let (lim, two) = if side == 0 { (s.da, 0) } else { (s.db, s.da.max(1)) };
        let met_key = s.gen << 13 | d << 8 | side;
        debug_assert!(side < 2); // only `walk` calls, and `s1` is 1 there
        #[cfg(not(any(audit, tiny, narrow)))]
        let cells = {
            (s.sd, s.slim, s.slow) = (d, lim, met_key as u64);
            unsafe { CELL_OF.0.as_ptr().add(two as usize) as *const u16 }
        };
        let mets = if d > 31 { 0 } else { 64 };
        // `few` below has made sure of the room of these three
        macro_rules! eq {
            ($l:expr, $r:expr) => {{
                debug_assert!(n < MAXC);
                unsafe {
                    *s.cl.get_unchecked_mut(n) = $l as u16;
                    *s.cr.get_unchecked_mut(n) = $r as u16;
                }
                n += 1;
            }};
        }
        macro_rules! put {
            ($c:expr, $v:expr) => {{
                debug_assert!(nk < MAXC);
                unsafe {
                    *s.kc.get_unchecked_mut(nk) = $c as u16;
                    *s.kv.get_unchecked_mut(nk) = $v;
                }
                nk += 1;
            }};
        }
        macro_rules! sig {
            ($c:expr, $tag:expr, $nargs:expr) => {{
                debug_assert!(ns < MAXC);
                unsafe {
                    *s.sc.get_unchecked_mut(ns) = $c as u16;
                    *s.sv.get_unchecked_mut(ns) = $tag as u32 | $nargs << 16;
                }
                ns += 1;
            }};
        }
        'out: loop {
            // (a label is seen only by a macro that is written behind it)
            macro_rules! stop {
                ($why:expr) => {{
                    sc().stop = $why;
                    break 'out;
                }};
            }
            // The node in cell z, e binders inside, is what the cell of the pattern's variable i holds; its value is that
            // cell. A binder of the walk (i < e + d) cannot occur in an argument: the difference is over `lim` then, too.
            macro_rules! is_var {
                ($z:expr, $i:expr) => {{
                    let j = ($i).wrapping_sub(e + d);
                    if j >= lim {
                        stop!(S_OUTER)
                    }
                    let v = 8 * j + 1 + 2 * (j < two) as u32;
                    if e == 0 {
                        eq!($z, v)
                    } else {
                        let i = s.nlifts;
                        if i >= MAXS {
                            stop!(S_LIMIT)
                        }
                        s.lifts[i] = Lifted { x: $z as u16, v: v as u16, by: e };
                        s.nlifts = i + 1
                    }
                    v
                }};
            }
            let r = nd(p);
            let nargs = r.nargs as u32;
            // One pattern puts down at most nargs + 3 equalities of each sort, and as many patterns that wait: nothing
            // below asks again. All four are below their sum, and MSP is the smaller limit; `NARGS_MAX` alone fails
            // that, but in the build `narrow`.
            const _: () = assert!(MSP <= MAXC && (cfg!(narrow) || crate::heap::NARGS_MAX as usize + 4 > MSP));
            let few = nargs as usize + 4;
            if n + nk + ns + msp + few > MSP || cfg!(narrow) {
                if nargs == crate::heap::NARGS_MAX as u32 || msp + few > MSP || n.max(nk).max(ns) + few > MAXC {
                    stop!(S_LIMIT)
                }
            }
            if fixed(r, e, side) {
                put!(c, p)
            } else if r.range as u32 <= e + d && r.range as u32 > e || r.range == RANGE_MAX {
                // (e is the number of binders this pattern is under, each has put down a `sig`: what is fixed has no
                // such range)
                stop!(S_OUTER)
            } else {
                match r.tag {
                    APP | CONST => {
                        let h = nd(r.head);
                        let mask = if h.tag == CONST && nargs <= 64 { self.k.tele(h.a).pmask } else { 0 };
                        // the arguments from the end, down to a prefix that an id settles. `end`: the cell of what is
                        // left
                        let (mut q, mut w, mut pos, mut end) = (r, p, nargs, c);
                        if pos != 0 && !fixed(q, e, side) {
                            s.inner = true;
                            // The visits of a spine: each one takes the first free place from the layer behind the last
                            // one's on.
                            let mut t = end as usize / 8;
                            loop {
                                #[cfg(not(any(audit, tiny, narrow)))]
                                if e == 0 && mets != 0 {
                                    // as many arguments as machine code can do
                                    let done;
                                    (done, w, end, pos, n, nk, msp) =
                                        unsafe { spine_args(w, end, pos, mask, n, nk, msp, cells) };
                                    q = nd(w);
                                    if done != 0 {
                                        break;
                                    }
                                    if s.stop != 0 {
                                        break 'out;
                                    }
                                    t = end as usize / 8
                                }
                                pos -= 1;
                                t += 1;
                                let mut f = unsafe { *s.free.get_unchecked(t) };
                                if f & (FULL | NO_LAYER) != 0 {
                                    t = layer_with_place(t);
                                    if t > LAYERS {
                                        stop!(S_LIMIT)
                                    }
                                    f = unsafe { *s.free.get_unchecked(t) }
                                }
                                let at = 8 * t + f as usize;
                                unsafe {
                                    *s.free.get_unchecked_mut(t) = f + 2;
                                    *(s.from.as_mut_ptr() as *mut u16).byte_add(at) = end as u16
                                }
                                end = at as u32;
                                let z = end + 1;
                                if mask >> (pos & 63) & 1 == 0 {
                                    let y = nd(q.b);
                                    if fixed(y, e, side) {
                                        put!(z, q.b)
                                    } else if y.tag == BVAR {
                                        is_var!(z, y.a);
                                    } else {
                                        let o = if e < mets { Self::met_at(q.b, met_key | e << 2, z) } else { 0 };
                                        if o != 0 {
                                            eq!(z, o)
                                        } else {
                                            unsafe { *s.ms.get_unchecked_mut(msp) = (z, q.b, e) }
                                            msp += 1
                                        }
                                    }
                                }
                                w = q.a;
                                q = nd(w);
                                if pos == 0 || fixed(q, e, side) {
                                    break;
                                }
                            }
                        }
                        if fixed(q, e, side) {
                            sig!(c, r.tag, nargs);
                            put!(end, w)
                        } else if q.tag == CONST {
                            sig!(c, r.tag, nargs);
                            // The word is read as a constant's name. Any other head (a lambda, a variable, a projection)
                            // has a number of another kind there, which a file can make equal to a name: the end's own
                            // kind is asked, too.
                            if end != c {
                                sig!(end, CONST, 0)
                            }
                            let (at, len) = self.k.lv.list_place(q.b);
                            if len > 8 {
                                stop!(S_LIMIT)
                            }
                            let z = self.visit(end);
                            put!(z, q.a);
                            self.levels_are(z + 1, at, len, side);
                            if s.stop != 0 {
                                break 'out;
                            }
                        } else if q.tag == BVAR && pos == 0 && q.a >= e {
                            // the head may have arguments of its own there: so many more than those
                            let v = is_var!(end, q.a);
                            if s.no >= MAXO {
                                stop!(S_LIMIT)
                            }
                            s.ol[s.no] = c as u16;
                            s.or[s.no] = v as u16;
                            s.oi[s.no] = APP as u32 | nargs << 16;
                            s.no += 1
                        } else {
                            stop!(S_PAT)
                        }
                    }
                    BVAR => {
                        is_var!(c, r.a);
                    }
                    PI | LAM => {
                        sig!(c, r.tag, 0);
                        let z = self.visit(c);
                        // `few` is 4: two more have room
                        unsafe {
                            *s.ms.get_unchecked_mut(msp) = (z, r.a, e);
                            *s.ms.get_unchecked_mut(msp + 1) = (z + 1, r.b, e + 1);
                        }
                        msp += 2;
                    }
                    SORT => {
                        sig!(c, SORT, 0);
                        let z = self.visit(c);
                        self.level_is(lw_cell(z), r.a, side);
                    }
                    _ => stop!(S_PAT),
                }
                // `visit` and the levels may have stopped
                if s.stop != 0 {
                    break;
                }
            }
            if msp == 0 {
                break;
            }
            msp -= 1;
            (c, p, e) = unsafe { *s.ms.get_unchecked(msp) };
        }
        s.n = n;
        s.nk = nk;
        s.ns = ns;
    }
    /// The levels of the list whose number is in cell z are the `len` (at most 8) from place `at` of the pool on: `leq`
    /// for each of them, written out.
    #[inline(always)]
    fn levels_are(&mut self, z: u32, at: u32, len: u32, side: u32) {
        let s = sc();
        let mut i = s.nl;
        macro_rules! level {
            ($c:expr, $row:expr, $rb:expr, $ro:expr, $li:expr) => {{
                debug_assert!(i < MAXL);
                unsafe {
                    *s.ll.get_unchecked_mut(i) = $c as u16;
                    *s.lo.get_unchecked_mut(i) = $row;
                    *s.rb.get_unchecked_mut(i) = $rb;
                    *s.ro.get_unchecked_mut(i) = $ro;
                    *s.li.get_unchecked_mut(i) = $li;
                }
                i += 1;
            }};
        }
        for j in 0..len {
            // the normal form of a level may make a list (audit): the pool is asked again each time
            let l = unsafe { self.k.lv.level_at(at + j) };
            let e = lv_ent(l);
            // room for this level and a name
            if e.key == l && e.p != LV_OP && i + 2 <= MAXL {
                if e.p == LV_CONST {
                    level!(z, row_list(j), NO_BYTES, C_ZERO, e.w as u32)
                } else {
                    let q = self.slot_of(e.p, side);
                    if q == 8 {
                        s.stop = S_LEVEL;
                        return;
                    }
                    let w = lw_head(side, q);
                    if first_time(side, q) {
                        let (c, row, _) = parts(w + TO_NAME);
                        level!(c, row, NO_BYTES, C_ZERO, e.p)
                    }
                    level!(z, row_list(j), word_bytes(side), (w + e.w) as u32, 0)
                }
            } else {
                s.nl = i;
                self.level_is(lw_list(j, z), l, side);
                if s.stop != 0 {
                    return;
                }
                i = s.nl
            }
        }
        s.nl = i
    }
    /// Was this pattern matched before in this program, at the same depths (below 32 and 64)? Then the cell it was matched
    /// with; if not, z is noted, and 0. low: program, d, e, side.
    #[inline(always)]
    fn met_at(p: u32, low: u32, z: u32) -> u32 {
        let key = (p as u64) << 32 | low as u64;
        let m = &mut sc().pmem[number_of(p) as usize & (PMEM - 1)];
        if m.0 == key {
            return m.1;
        }
        *m = (key, z);
        0
    }

    // --------------------------------------------------------------------------------------------- both terms at once
    /// Variable i of A against variable j of B.
    #[inline(always)]
    fn two_vars(&mut self, i: u32, j: u32) {
        let l = self.cell(0, i);
        let r = self.cell(1, j);
        if sc().stop != 0 {
            return;
        }
        if i | j < 8 {
            let m = 1u64 << (i << 3 | j);
            if sc().vv & m != 0 {
                return;
            }
            sc().vv |= m;
        }
        self.cmp(l, r);
    }
    fn walk(&mut self, a: u32, b: u32) {
        // the stack: `ps[0..psp]` below the top, the top itself in registers (it is the one popped next). Nobody reads
        // `psp` or `ps` outside this function (the reset clears `psp`), so nothing is written back to `Sc`.
        let mut psp = 0usize;
        // tx == u32::MAX: no top (a node id is a multiple of 4, so never all ones)
        let (mut tx, mut ty, mut td) = (u32::MAX, 0u32, 0u32);
        macro_rules! push {
            ($x:expr, $y:expr, $d:expr) => {{
                let (x, y, d) = ($x, $y, $d);
                let (p, q) = (nd(x), nd(y));
                // the tests are ordered by how often they decide (counted on the replay): two_vars 50,322, x == y and
                // fixed 8,242, the memo 12,195, a store 155,237 of 225,996 calls
                if p.tag == BVAR && q.tag == BVAR && p.a >= d && q.a >= d {
                    self.two_vars(p.a - d, q.a - d);
                } else if !(x == y && fixed(p, d, 0)) {
                    let s = sc();
                    let z = &mut s.wm[number_of(x ^ y << 1) as usize & (WM - 1)];
                    let key = ((x as u64) << 32 | y as u64, (d as u64) << 32 | s.gen as u64);
                    if *z != key {
                        *z = key;
                        if tx != u32::MAX {
                            unsafe { *s.ps.get_unchecked_mut(psp) = (tx, ty, td) };
                            psp += 1;
                        }
                        tx = x;
                        ty = y;
                        td = d;
                    }
                }
            }};
        }
        push!(a, b, 0);
        loop {
            let (mut x, mut y, d);
            if tx != u32::MAX {
                x = tx;
                y = ty;
                d = td;
                tx = u32::MAX;
            } else if psp != 0 {
                psp -= 1;
                let e = unsafe { *sc().ps.get_unchecked(psp) };
                x = e.0;
                y = e.1;
                d = e.2;
            } else {
                break;
            }
            // stop is set only by the calls of the last turn: asked here, behind them; work is one inc and one compare
            if sc().stop != 0 {
                break;
            }
            sc().work += 1;
            if sc().work > WORK {
                sc().stop = S_LIMIT;
                break;
            }
            let (mut p, mut q) = (nd(x), nd(y));
            // a subterm's range is at most its parent's plus one a binder; `spines` refused ranges over 64 and WORK
            // steps cannot pass 65,000 binders, so only `tiny` (RANGE_MAX 2100) needs this test
            if (cfg!(tiny) && (p.range == RANGE_MAX || q.range == RANGE_MAX))
                || psp + p.nargs as usize > 252
            {
                sc().stop = S_LIMIT;
                return;
            }
            if p.tag == BVAR && p.a >= d {
                let l = self.cell(0, p.a - d);
                if sc().stop == 0 {
                    let s1 = sc().s1;
                    self.matchp(l, y, s1, d)
                }
                continue;
            }
            if q.tag == BVAR && q.a >= d {
                let r = self.cell(1, q.a - d);
                if sc().stop == 0 {
                    self.matchp(r, x, 0, d)
                }
                continue;
            }
            if p.tag != q.tag {
                sc().stop = if p.tag == LAM || q.tag == LAM { S_ETA } else { S_KIND };
                return;
            }
            match p.tag {
                APP => {
                    if p.nargs != q.nargs || p.nargs == crate::heap::NARGS_MAX {
                        sc().stop = S_ARITY;
                        return;
                    }
                    let mut pos = p.nargs as u32;
                    let (g, h) = (nd(p.head), nd(q.head));
                    let mut mask = 0;
                    if g.tag == CONST && h.tag == CONST {
                        if g.a != h.a {
                            sc().stop = S_HEAD;
                            return;
                        }
                        if pos <= 64 {
                            mask = self.k.tele(g.a).pmask
                        }
                    }
                    while pos > 0 {
                        if x == y && fixed(p, d, 0) {
                            break;
                        }
                        pos -= 1;
                        if mask >> (pos & 63) & 1 == 0 {
                            push!(p.b, q.b, d)
                        }
                        x = p.a;
                        y = q.a;
                        p = nd(x);
                        q = nd(y);
                    }
                    if pos == 0 {
                        push!(x, y, d)
                    }
                }
                PI | LAM => {
                    push!(p.b, q.b, d + 1);
                    push!(p.a, q.a, d)
                }
                LET => {
                    push!(p.c, q.c, d + 1);
                    push!(p.b, q.b, d);
                    push!(p.a, q.a, d)
                }
                SORT => {
                    let s1 = sc().s1;
                    self.levels(p.a, 0, q.a, s1)
                }
                CONST => {
                    if p.a != q.a {
                        sc().stop = S_HEAD;
                        return;
                    }
                    self.lists(p.b, q.b)
                }
                PROJ => {
                    if p.a != q.a || p.b != q.b {
                        sc().stop = S_PROJ;
                        return;
                    }
                    push!(p.c, q.c, d)
                }
                BVAR => {
                    sc().stop = S_LOCAL;
                    return;
                }
                _ => {
                    if x != y {
                        sc().stop = S_LIT;
                        return;
                    }
                }
            }
        }
    }
}
/// The arguments of a spine as the loop in `matchp` does them, for a pattern below no binder of its own (e = 0) and
/// d < 32: from node w on (`pos` arguments are left, the visit before went to cell `end`) until none is left or w is
/// fixed. The first value is 0 when it stands before an argument that the loop has to do (the next layer is full or the
/// last), or after a refusal, which is in `stop`.
///
/// What it rests on: `few` has made sure of the room in `cl`, `kc` and `ms`; pos is not 0 and w is not fixed; the build
/// is none in which a memo is small. cells: the row of `CELL_OF`.
#[cfg(not(any(audit, tiny, narrow)))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn spine_args(
    w: u32,
    end: u32,
    mut pos: u32,
    mask: u64,
    mut n: usize,
    mut nk: usize,
    mut msp: usize,
    cells: *const u16,
) -> (u32, u32, u32, u32, usize, usize, usize) {
    use std::mem::offset_of;
    const _: () = assert!(offset_of!(Rec, a) == 8 && offset_of!(Rec, b) == 12 && offset_of!(Rec, range) == 26);
    const _: () = assert!(offset_of!(Rec, tag) == 28 && offset_of!(Rec, flags) == 29 && F_LP == 1 && NU == 4);
    const _: () = assert!(std::mem::size_of::<(u64, u32)>() == 16 && offset_of!((u64, u32), 0) == 0);
    const _: () = assert!(std::mem::size_of::<(u32, u32, u32)>() == 12 && offset_of!((u64, u32), 1) == 8);
    const _: () = assert!(offset_of!((u32, u32, u32), 0) == 0 && offset_of!((u32, u32, u32), 1) == 4);
    let done: u32;
    // the upper halves are 0: they are parts of addresses
    let (mut w64, mut end64) = (w as u64, end as u64);
    std::arch::asm!(
        // the mask of proofs: argument pos - 1 is the highest bit
        "mov {t:e}, {pos:e}",
        "neg {t:e}",
        "shlx {mask}, {mask}, {t}",
        "mov {t:e}, {end:e}",
        "shr {t:e}, 3",
        "2:",
        // the visit: the next layer, unless it is full or none
        "inc {t:e}",
        "movzx {f:e}, byte ptr [{sc} + {FREE} + {t}]",
        "test {f:l}, {ODD}",
        "jnz 7f",
        "mov word ptr [{sc} + {FROM} + {f} + 8*{t}], {end:x}",
        "lea {end:e}, [{f} + 8*{t}]",
        "add byte ptr [{sc} + {FREE} + {t}], 2",
        "mov {y:e}, dword ptr [{base} + 8*{w} + 12]",
        "add {mask}, {mask}",
        "jc 5f",
        "lea {f:e}, [{end} + 1]",
        // range (16 bits), tag, flags: fixed is no variable and no level parameter
        "test dword ptr [{base} + 8*{y} + 26], 0x0100ffff",
        "jz 3f",
        "cmp byte ptr [{base} + 8*{y} + 28], {BVAR}",
        "jne 4f",
        // `is_var` with e = 0
        "mov {y:e}, dword ptr [{base} + 8*{y} + 8]",
        "sub {y:e}, dword ptr [{sc} + {D}]",
        "cmp {y:e}, dword ptr [{sc} + {LIM}]",
        "jae 8f",
        "movzx {y:e}, word ptr [{cells} + 2*{y}]",
        "6:", // `eq`
        "mov word ptr [{sc} + {CL} + 2*{n}], {f:x}",
        "mov word ptr [{sc} + {CR} + 2*{n}], {y:x}",
        "inc {n:e}",
        "5:",
        "mov {w:e}, dword ptr [{base} + 8*{w} + 8]",
        "dec {pos:e}",
        "jz 9f",
        "test dword ptr [{base} + 8*{w} + 26], 0x0100ffff",
        "jnz 2b",
        "jmp 9f",
        "3:", // `put`
        "mov word ptr [{sc} + {KC} + 2*{nk}], {f:x}",
        "mov dword ptr [{sc} + {KV} + 4*{nk}], {y:e}",
        "inc {nk:e}",
        "mov {w:e}, dword ptr [{base} + 8*{w} + 8]",
        "dec {pos:e}",
        "jz 9f",
        "test dword ptr [{base} + 8*{w} + 26], 0x0100ffff",
        "jnz 2b",
        "jmp 9f",
        "4:", // `met_at`: the place, the key
        "lea {m:e}, [4*{y}]",
        "and {m:e}, {PMEM_AT}",
        "mov {k:e}, {y:e}",
        "shl {k}, 32",
        "or {k}, qword ptr [{sc} + {LOW}]",
        "cmp {k}, qword ptr [{sc} + {PM} + {m}]",
        "je 20f",
        "mov qword ptr [{sc} + {PM} + {m}], {k}",
        "mov dword ptr [{sc} + {PM} + {m} + 8], {f:e}",
        "lea {m:e}, [{msp} + 2*{msp}]", // it waits
        "mov dword ptr [{sc} + {MS} + 4*{m}], {f:e}",
        "mov dword ptr [{sc} + {MS} + 4*{m} + 4], {y:e}",
        "mov dword ptr [{sc} + {MS} + 4*{m} + 8], 0",
        "inc {msp:e}",
        "jmp 5b",
        "20:",
        "mov {y:e}, dword ptr [{sc} + {PM} + {m} + 8]",
        "jmp 6b",
        "8:", // no variable of the side: no program
        "mov dword ptr [{sc} + {STOP}], {OUTER}",
        "7:",
        "xor {t:e}, {t:e}",
        "9:",
        sc = sym SC, base = in(reg) rec(0), cells = in(reg) cells,
        w = inout(reg) w64, end = inout(reg) end64, pos = inout(reg) pos, mask = inout(reg) mask => _,
        n = inout(reg) n, nk = inout(reg) nk, msp = inout(reg) msp,
        t = out(reg) done, f = out(reg) _, y = out(reg) _, m = out(reg) _, k = out(reg) _,
        FREE = const offset_of!(Sc, free), FROM = const offset_of!(Sc, from), ODD = const FULL | NO_LAYER, BVAR = const BVAR,
        D = const offset_of!(Sc, sd), LIM = const offset_of!(Sc, slim), LOW = const offset_of!(Sc, slow),
        CL = const offset_of!(Sc, cl), CR = const offset_of!(Sc, cr), KC = const offset_of!(Sc, kc), KV = const offset_of!(Sc, kv),
        PM = const offset_of!(Sc, pmem), PMEM_AT = const (PMEM - 1) * 16, MS = const offset_of!(Sc, ms),
        STOP = const offset_of!(Sc, stop), OUTER = const S_OUTER,
        options(nostack)
    );
    (done, w64 as u32, end64 as u32, pos, n, nk, msp)
}
/// The cell of variable j of a side, in the row of the side's `two` (`matchp`): `Comp::cell` without its refusal.
#[cfg(not(any(audit, tiny, narrow)))]
static CELL_OF: A32<[[u16; 64]; 65]> = A32({
    let mut a = [[0; 64]; 65];
    let mut two = 0;
    while two < 65 {
        let mut j = 0;
        while j < 64 {
            a[two][j] = 8 * j as u16 + if j < two { 3 } else { 1 };
            j += 1
        }
        two += 1
    }
    a
});
/// Eight entries of an array, from i on, as one value.
#[inline(always)]
unsafe fn eight<T: Copy>(a: &[T], i: usize) -> [T; 8] {
    debug_assert!(i + 8 <= a.len());
    *(a.as_ptr().add(i) as *const [T; 8])
}
#[inline(always)]
unsafe fn set8<T: Copy>(a: &mut [T], i: usize, x: [T; 8]) {
    debug_assert!(i + 8 <= a.len());
    *(a.as_mut_ptr().add(i) as *mut [T; 8]) = x
}
/// Programs are written with it, one part behind the other.
struct Pen(usize);
impl Pen {
    #[inline(always)]
    unsafe fn put<T>(&mut self, x: T) {
        std::ptr::write_unaligned(self.0 as *mut T, x);
        self.0 += std::mem::size_of::<T>()
    }
    /// A `Consts`, field by field: built as a value first it goes over the stack.
    #[inline(always)]
    unsafe fn two(&mut self, at: [u16; 8], is: [u32; 8]) {
        const _: () = assert!(std::mem::size_of::<Consts>() == 48 && std::mem::size_of::<Levels8>() == 144);
        self.put(at);
        self.put(is)
    }
    /// A `Pairs`.
    #[inline(always)]
    unsafe fn three(&mut self, l: [u16; 8], r: [u16; 8], is: [u32; 8]) {
        const _: () = assert!(std::mem::size_of::<Pairs>() == 64);
        self.put(l);
        self.put(r);
        self.put(is)
    }
}
/// Eight cells that hold 0: what fills up a block. Node 0 has a record of zeroes.
const NO_CELLS: [u16; 8] = [C_ZERO as u16; 8];
impl Comp<'_> {
    /// A program without visits but those of the last four arguments, if this is one.
    #[inline(always)]
    unsafe fn small(&mut self, key: u64, at: usize) -> Option<Ent> {
        let s = sc();
        if s.inner || s.nk + s.n > 4 || s.nl > 8 || s.nops + s.nlifts != 0 {
            return None;
        }
        let mut o = Small { f: [NO_BYTES; 4], x: [NO_BYTES; 4], is: [0; 4], lf: [31; 8], lx: [31; 8], lis: [0; 8] };
        let mut most = [0, 0];
        for i in 0..s.nk + s.n {
            let (l, r) = if i < s.nk {
                o.is[i] = s.kv[i];
                (s.kc[i] as u32, None)
            } else {
                (s.cl[i - s.nk] as u32, Some(s.cr[i - s.nk] as u32))
            };
            for c in [Some(l), r].into_iter().flatten() {
                // which argument of which side stands in cell c: see `cell`
                let j = c / 8;
                let side = c & 7 != 1 || j != 0 && j >= s.da;
                let to = if side { &mut o.x[i] } else { &mut o.f[i] };
                if j >= 4 || *to != NO_BYTES {
                    return None;
                }
                *to = word_bytes(j);
                most[side as usize] = most[side as usize].max(j + 1)
            }
        }
        for i in 0..s.nl {
            let right = if s.rb[i] == NO_BYTES { C_ZERO } else { C_HEAD + (s.rb[i] & 255) / 4 };
            for (c, row) in [(s.ll[i] as u32, s.lo[i]), (right, s.ro[i])] {
                if (c, row) == (C_ZERO, C_ZERO) {
                    continue;
                }
                let to = match c {
                    C_HEAD => &mut o.lf[i],
                    C_HEAD2 => &mut o.lx[i],
                    _ => return None,
                };
                if *to != 31 {
                    return None;
                }
                *to = ((row - W_HEADS) >> ROW_H) as u8
            }
            o.lis[i] = s.li[i]
        }
        let lv = s.nl != 0;
        if !lv && most == [0, 0] {
            return Some(Ent { key, run: at_yes(), off: 0, kind: 1 });
        }
        Pen(at).put(o);
        st().clen += std::mem::size_of::<Small>() / 4;
        let run = LKE_PAIR_SMALL[(most[0] * 5 + most[1]) as usize + if lv { 25 } else { 0 }];
        Some(Ent { key, run, off: at as u32, kind: small_kind(most[0], most[1], lv) })
    }
    /// All of the program is known: it is written down. The arrays go over in pieces of eight; what stands behind the
    /// last equality of a sort holds always.
    unsafe fn write(&mut self, key: u64, at: usize) -> Ent {
        let s = sc();
        let last = last_layer();
        // the layers, four at a time; what is too much is written over
        let mut i = 0;
        loop {
            std::ptr::write_unaligned(
                (at + 8 * i) as *mut [[u16; 4]; 4],
                *(s.from.as_ptr().add(1 + i) as *const [[u16; 4]; 4]),
            );
            i += 4;
            if i >= last {
                break;
            }
        }
        let head = at + 8 * last;
        let mut pen = Pen(head + std::mem::size_of::<Prog>());
        // nodes
        set8(&mut s.sc, s.ns, NO_CELLS);
        set8(&mut s.sv, s.ns, [0; 8]);
        let ns = blocks(s.ns);
        for i in 0..ns {
            pen.two(eight(&s.sc, 8 * i), eight(&s.sv, 8 * i))
        }
        // constants; the last ones fill up the last block of pairs, the others have blocks of their own
        set8(&mut s.kc, s.nk, NO_CELLS);
        set8(&mut s.kv, s.nk, [0; 8]);
        let more = (s.n.wrapping_neg() & 7).min(s.nk);
        let own = s.nk - more;
        let nk = blocks(own);
        for i in 0..nk {
            pen.two(eight(&s.kc, 8 * i), eight(&s.kv, 8 * i))
        }
        let nc = blocks(s.n);
        if nc != 0 {
            let mut is = [0; 16];
            if s.n & 7 != 0 {
                set8(&mut s.cl, s.n, eight(&s.kc, own));
                set8(&mut s.cr, s.n, NO_CELLS);
                set8(&mut is, s.n & 7, eight(&s.kv, own))
            }
            for i in 0..nc - 1 {
                pen.three(eight(&s.cl, 8 * i), eight(&s.cr, 8 * i), [0; 8])
            }
            let i = 8 * (nc - 1);
            pen.three(eight(&s.cl, i), eight(&s.cr, i), eight(&is, 0))
        }
        let no = blocks(s.no);
        if no != 0 {
            set8(&mut s.ol, s.no, NO_CELLS);
            set8(&mut s.or, s.no, NO_CELLS);
            set8(&mut s.oi, s.no, [0; 8]);
            for i in 0..no {
                pen.three(eight(&s.ol, 8 * i), eight(&s.or, 8 * i), eight(&s.oi, 8 * i))
            }
        }
        // levels: what is made of others, then the equalities
        let levels = pen.0;
        for i in 0..s.nops {
            let (x, y, op) = s.ops[i];
            let ((bx, ox, cx), (by, oy, cy)) = (parts(x), parts(y));
            pen.put(LevelOp { bx, by, ox, oy, cx, cy: cy | op << 28, to: C_MADE + i as u32 })
        }
        let lv = blocks(s.nl);
        if lv != 0 {
            set8(&mut s.ll, s.nl, NO_CELLS);
            set8(&mut s.lo, s.nl, [C_ZERO; 8]);
            set8(&mut s.rb, s.nl, [NO_BYTES; 8]);
            set8(&mut s.ro, s.nl, [C_ZERO; 8]);
            set8(&mut s.li, s.nl, [0; 8]);
            for i in (0..8 * lv).step_by(8) {
                pen.two(eight(&s.ll, i), eight(&s.lo, i));
                pen.put(eight(&s.rb, i));
                pen.put(eight(&s.ro, i));
                pen.put(eight(&s.li, i));
            }
        }
        let lifts = pen.0;
        for i in 0..s.nlifts {
            pen.put(s.lifts[i])
        }
        // where the machine code goes on
        // Every general program begins with LKE_PB_FIRST, which leaves
        // both children available to the success continuation.
        let after = if s.nlifts != 0 { LKE_PAIR_WAYS[1] } else { LKE_PAIR_WAYS[8] };
        let then = match (s.nops, lv) {
            (0, 0) => after,
            (0, 1..=4) => LKE_PAIR_LEVELS[lv],
            _ => LKE_PAIR_LEVELS[0],
        };
        let terms = if ns + nk + nc + no == 0 {
            then
        } else if ns.max(nk).max(nc) <= 3 && no <= 1 {
            LKE_PAIR_TERMS[((ns * 4 + nk) * 4 + nc) * 2 + no]
        } else {
            LKE_PAIR_WAYS[2]
        };
        Pen(head).put(Prog {
            terms,
            then,
            after,
            levels: levels as u32,
            lifts: lifts as u32,
            layers: last as u8,
            s: ns as u8,
            k: nk as u8,
            c: nc as u8,
            o: no as u8,
            ops: s.nops as u8,
            lv: lv as u8,
            pad: 0,
            nlifts: s.nlifts as u64,
        });
        // whole words, and an even number of them
        st().clen += (pen.0 - at + 7) / 8 * 2;
        Ent { key, run: LKE_PAIR_VISITS[last.min(VISITS + 1)], off: head as u32, kind: GENERAL }
    }
}
/// The machine code's address for "yes".
#[inline(always)]
unsafe fn at_yes() -> u64 {
    LKE_PAIR_WAYS[0]
}
const C_HEAD2: u32 = C_HEAD + 1;
/// The numbers 0 to 63, `free` with no layer in use, and what the layers of the spines read: both sides, or one.
#[repr(align(32))]
struct A32<T>(T);
static LAYER_NO: A32<[u8; 64]> = A32({
    let mut a = [0; 64];
    let mut t = 0;
    while t < 64 {
        a[t] = t as u8;
        t += 1
    }
    a
});
static NONE_USED: [u8; FREE] = {
    let mut a = [0; FREE];
    let mut t = LAYERS + 1;
    while t < FREE {
        a[t] = NO_LAYER;
        t += 1
    }
    a
};
/// 64 layers and the rest of a piece of eight.
const SPINE: usize = 72;
const fn spine_from(both: bool) -> [[u16; 4]; SPINE] {
    let mut a = [[C_ZERO as u16; 4]; SPINE];
    let mut t = 1;
    while t < SPINE {
        a[t][0] = 8 * t as u16 - 8;
        if both {
            a[t][1] = 8 * t as u16 - 6
        }
        t += 1
    }
    a
}
static FROM_BOTH: [[u16; 4]; SPINE] = spine_from(true);
static FROM_ONE: [[u16; 4]; SPINE] = spine_from(false);
/// What the compiler starts with: no layer has anything.
pub const EMPTY: Sc = {
    let mut s: Sc = unsafe { std::mem::zeroed() };
    s.free = NONE_USED;
    s.from = [[C_ZERO as u16; 4]; LAYERS + 16];
    s
};
impl Kernel {
    /// The program of a pair. f, x: the spines it is asked for (their heads show where a parameter's level lies).
    /// key: domain << 32 | the type of the argument, its lowest two bits the mode: see `LEVEL` in `pair_dom.rs`.
    #[cold]
    #[inline(never)]
    pub(super) unsafe fn pair_compile(&mut self, key: u64, f: u32, x: u32) -> Ent {
        let start = room();
        let (a, mode, b) = ((key >> 32) as u32, key as u32 & 3, key as u32 & !3);
        st().st.miss += 1;
        // The root step of walk sometimes decides the whole program before it
        // needs a single cell. Leave the scratch and its generation untouched.
        if mode == 0 && !COUNT {
            let (p, q) = (nd(a), nd(b));
            if a == b && fixed(p, 0, 0) {
                return Ent { key, run: at_yes(), off: 0, kind: 1 };
            }
            if (p.tag != q.tag && p.tag != BVAR && q.tag != BVAR)
                || (p.tag == CONST && q.tag == CONST && p.a != q.a)
                || (p.tag == APP && q.tag == APP && p.nargs != q.nargs)
            {
                return Ent { key, run: LKE_PAIR_WAYS[3], off: 0, kind: 0 };
            }
        }
        let s = sc();
        // the layers of the last program are empty again, those behind them are (with the first program all are filled)
        let (mut t, last) = (0, last_layer());
        loop {
            *(s.from.as_mut_ptr().add(t) as *mut [[u16; 4]; 8]) = [[C_ZERO as u16; 4]; 8];
            t += 8;
            if t > last {
                break;
            }
        }
        *(s as *mut Sc as *mut [[u64; 4]; ZEROES / 32]) = [[0; 4]; ZEROES / 32];
        s.gen = (s.gen + 1) & ((1 << GENB) - 1);
        if s.gen == 0 {
            // the memos hold the number of the program: it starts again, they are emptied
            s.lm = [(0, 0); LM];
            s.cm = [(0, 0); CM];
            s.wm = [(0, 0); WM];
            s.pmem = [(0, 0); PMEM];
            s.gen = 1;
        }
        s.head = [f, x];
        s.s1 = if mode == 0 { 1 } else { 2 };
        let mut c = Comp { k: self };
        c.spines(nd(a).range as u32, if mode == 0 { nd(b).range as u32 } else { 0 });
        match mode {
            _ if sc().stop != 0 => {}
            0 => c.walk(a, b),
            LEVEL => {
                let (r, b) = (nd(a), b >> 2);
                if r.tag == SORT {
                    c.levels(r.a, 0, b, 2)
                } else if r.tag == BVAR {
                    let l = c.cell(0, r.a);
                    c.sig(l, SORT, 0);
                    let z = c.visit(l);
                    c.leq(lw_cell(z), lw_is(b))
                } else {
                    sc().stop = S_MODE
                }
            }
            LITERAL => {
                let r = nd(a);
                if a == b {
                } else if r.tag == BVAR {
                    let l = c.cell(0, r.a);
                    c.put(l, b)
                } else {
                    sc().stop = S_MODE
                }
            }
            _ => sc().stop = S_MODE,
        }
        if sc().stop != 0 {
            if COUNT {
                st().st.stop[sc().stop as usize] += 1
            }
            return Ent { key, run: LKE_PAIR_WAYS[3], off: 0, kind: 0 };
        }
        let at = code().add(start) as usize;
        match c.small(key, at) {
            Some(e) => e,
            None => c.write(key, at),
        }
    }
}
