//! One-sided programs, for arguments that are variables of the context.
//!
//! At `f x` where x is variable j of the context: is the domain A of f, under the arguments and levels of f, the type T
//! of the variable, read j + 1 binders further in? The program belongs to A alone. T is not compiled: it is read as a
//! node, and stands where the variable was bound. A yes: the same term, but for (1) proofs in positions that are proofs
//! for all values of the levels, where constant, levels and the other arguments agree, (2) levels equal for all values
//! of the parameters, (3) definitions that only pass on an argument, or give a closed term without levels (`peel`:
//! delta and beta). Else: not known. Nothing here depends on the context, so programs and memos live for the whole run.
use super::code::*;
use crate::heap::*;
use crate::info::*;
use crate::kernel::*;
use std::arch::x86_64::*;
use std::ptr::{addr_of, addr_of_mut};

// The build with small tables fills and empties these all the time
const OB: usize = if TINY { 1500 } else { 1 << 25 }; // words of code
const PB: u32 = if TINY { 3 } else { 20 }; // places for programs
const MB: u32 = if TINY { 2 } else { 19 }; // places of the memos of levels and of lifts
const LB: u32 = if TINY { 2 } else { 16 }; // of the memo of closed patterns
const TOP: usize = 64; // cells 0..64: the arguments of f from the end; then T, then what stands inside it
/// A memo of what was found equal. `key` 0: empty (no node, no list with an entry here has the number 0).
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct M4 {
    key: u64,
    c: u32,
    d: u32,
}
const M0: M4 = M4 { key: 0, c: 0, d: 0 };
static mut OC: Al<[u32; OB]> = Al([0; OB]);
static mut OLEN: usize = 1;
static mut PROG: Al<[[u32; 2]; 1 << PB]> = Al([[0; 2]; 1 << PB]); // domain -> its program
static mut NPROG: usize = 0;
static mut ENVM: Al<[M4; 1 << MB]> = Al([M0; 1 << MB]); // (levels in the pattern, head of f) -> levels
static mut LIFM: Al<[M4; 1 << MB]> = Al([M0; 1 << MB]); // (argument, node, by how much and below how many) found equal
static mut LEVM: Al<[M4; 1 << LB]> = Al([M0; 1 << LB]); // (closed pattern, head of f) -> node
static mut CELLS: Al<[u32; 1024]> = Al([0; 1024]);
static mut LST: [(u32, u32, u32); 1024] = [(0, 0, 0); 1024];
static mut LSN: [(u32, u32, u32, u32); 256] = [(0, 0, 0, 0); 256];
static mut WALKS: u32 = 0;
static mut WORK: [(u32, u32, u32); 512] = [(0, 0, 0); 512];

// what a program is: one word, then
const ID: u32 = 1; // node: closed, no parameter
const VAR: u32 = 2; // argument k of f
const ONE: u32 = 3; // kind and number, constant, levels, k: `C.{ls} #k`
const GEN: u32 = 4; // segments
const CON: u32 = 5; // constant, levels
const SRT: u32 = 6; // level
const LEV: u32 = 7; // node: closed, with parameters
const STOP: u32 = 8;
// a segment: cell | arguments << 16 | S_* << 24 | last << 31, kind and number, constant, levels, then words
const S_FULL: u32 = 0; // a constant with all its arguments
const S_REST: u32 = 1; // the last arguments, then a word for what is left
const S_VAR: u32 = 2; // the same below a variable: there may be more arguments on the other side
const S_BIND: u32 = 3; // a lambda or Pi: body, then binder type
                       // a word: this very node (its low bits are 0); k << 2 | W_ARG: argument k of f; or, with more
                       // above bit 4,
const W_ARG: u32 = 1;
const W_LEV: u32 = 2; // next word: a pattern without open variables, with parameters
const W_SKIP: u32 = 2 | 1 << 2;
const W_CELL: u32 = 2 | 2 << 2; // cell << 4: goes to it and has a segment of its own
const W_VAR: u32 = 2 | 3 << 2; // d << 12 | k << 4: argument k of f below d binders
const _: () = assert!(NU == 4);
// levels: 0 none; the number of a list, or of a level with L_SORT; L_LP: with parameters
const L_LP: u32 = 1 << 30;
const L_SORT: u32 = 1 << 31;

#[inline(always)]
fn sig(r: &Rec) -> u32 {
    unsafe { *(r as *const Rec as *const u32).add(7) & SIG }
}
#[cold]
pub fn forget_one() {
    unsafe {
        for z in (*addr_of_mut!(PROG)).0.iter_mut() {
            *z = [0; 2]
        }
        for m in [addr_of_mut!(ENVM.0), addr_of_mut!(LIFM.0)] {
            for z in (*m).iter_mut() {
                *z = M0
            }
        }
        for z in (*addr_of_mut!(LEVM)).0.iter_mut() {
            *z = M0
        }
        OLEN = 1;
        NPROG = 0;
    }
}
/// x seen through definitions `fun x1 .. xm => #i` and `fun x1 .. xm => B`, B closed and without levels, given just m
/// arguments. Read off the value: no name is looked at.
#[inline(never)]
fn peel(mut x: u32) -> u32 {
    for _ in 0..64 {
        let r = nd(x);
        if r.tag != APP {
            return x;
        }
        let h = nd(r.head);
        if h.tag != CONST {
            return x;
        }
        let i = inf(h.a);
        if i.kind != K_DEF {
            return x;
        }
        let (mut v, mut m) = (i.value, 0u32);
        while nd(v).tag == LAM && m <= 60 {
            v = nd(v).b;
            m += 1
        }
        // a full `nargs` says "so many or more"
        if m > 60 || r.nargs == NARGS_MAX || m != r.nargs as u32 {
            return x;
        }
        let b = nd(v);
        if b.tag == BVAR {
            for _ in 0..b.a {
                x = nd(x).a
            }
            x = nd(x).b;
        } else if b.range == 0 && b.flags & F_LP == 0 && b.tag != LAM {
            x = v
        } else {
            return x;
        }
    }
    x
}
impl Kernel {
    #[inline(never)]
    unsafe fn one_compile(&mut self, p0: u32) -> u32 {
        if OLEN + 1400 > OB || NPROG * 4 > 3 << PB {
            forget_one()
        }
        let c = addr_of_mut!(OC) as *mut u32;
        let o = OLEN;
        let end = self.one_words(peel(p0), c, o);
        OLEN = if end == 0 {
            *c.add(o) = STOP;
            o + 1
        } else {
            end
        };
        let tab = addr_of_mut!(PROG) as *mut [u32; 2];
        let mut i = _mm_crc32_u32(0, p0) as usize & ((1 << PB) - 1);
        while (*tab.add(i))[0] != 0 {
            i = (i + 1) & ((1 << PB) - 1)
        }
        *tab.add(i) = [p0, o as u32];
        NPROG += 1;
        o as u32
    }
    /// A number that would run into the marks ends the run: 2^30 lists or levels.
    fn one_list(&self, ls: u32) -> u32 {
        if ls >= L_LP {
            limit("pair: too many lists of levels")
        }
        if self.lv.list_has_param(ls) {
            ls | L_LP
        } else {
            ls
        }
    }
    /// Writes the program of p at o; where it ends, 0: no program.
    unsafe fn one_words(&mut self, p: u32, c: *mut u32, o: usize) -> usize {
        let r = nd(p);
        macro_rules! put { ($($i:literal $v:expr),*) => {{ $(*c.add(o + $i) = $v;)* }} }
        if r.range == RANGE_MAX {
            return 0;
        }
        if r.range == 0 {
            if r.flags & F_LP == 0 {
                put!(0 ID, 1 p);
                return o + 2;
            }
            match r.tag {
                CONST => {
                    let l = self.one_list(r.b);
                    put!(0 CON, 1 r.a, 2 l);
                    return o + 3;
                }
                SORT => {
                    if r.a >= L_LP {
                        limit("pair: too many levels")
                    }
                    put!(0 SRT, 1 r.a | L_LP | L_SORT);
                    return o + 2;
                }
                _ => {
                    put!(0 LEV, 1 p);
                    return o + 2;
                }
            }
        }
        if r.tag == BVAR {
            if r.a >= 64 {
                return 0;
            }
            put!(0 VAR, 1 r.a);
            return o + 2;
        }
        let work = addr_of_mut!(WORK) as *mut (u32, u32, u32);
        *work = (TOP as u32, p, 0); // cell, pattern, binders above it inside p
        let (mut i, mut n, mut nc, mut da, mut e, mut last) = (0usize, 1usize, TOP as u32 + 1, 0u32, o + 1, 0usize);
        while i < n {
            let (cell, x, d) = *work.add(i);
            i += 1;
            if n > 200 || e > o + 900 || d > 60 {
                return 0;
            }
            let r = nd(x);
            last = e;
            macro_rules! word {
                ($y:expr, $d:expr) => {{
                    let (y, d) = (peel($y), $d);
                    let q = nd(y);
                    if q.range as u32 <= d {
                        if q.flags & F_LP == 0 {
                            *c.add(e) = y
                        } else {
                            *c.add(e) = W_LEV;
                            e += 1;
                            *c.add(e) = y
                        }
                    } else if q.tag == BVAR {
                        let k = q.a - d;
                        if k >= 64 {
                            return 0;
                        }
                        da = da.max(k + 1);
                        *c.add(e) = if d == 0 { k << 2 | W_ARG } else { W_VAR | d << 12 | k << 4 };
                    } else {
                        if nc > 1000 || n >= 500 || q.range == RANGE_MAX {
                            return 0;
                        }
                        *work.add(n) = (nc, y, d);
                        n += 1;
                        *c.add(e) = W_CELL | nc << 4;
                        nc += 1;
                    }
                    e += 1;
                }};
            }
            match r.tag {
                APP => {
                    let h = nd(r.head);
                    let m = r.nargs as u32;
                    if h.tag != CONST && h.tag != BVAR || m == NARGS_MAX as u32 {
                        return 0;
                    } // the head is a lambda, a projection, ..
                    let mask = if h.tag == CONST && m <= 64 { self.tele(h.a).pmask } else { 0 };
                    let k0 = e;
                    e += 4;
                    let (mut y, mut pos) = (x, m);
                    loop {
                        let q = nd(y);
                        if q.tag != APP || q.range as u32 <= d {
                            break;
                        }
                        if m - pos >= 60 {
                            return 0;
                        } // before anything is written: a segment is at most 4 + 2 * 61 words
                        pos -= 1;
                        y = q.a;
                        if mask >> (pos & 63) & 1 != 0 {
                            *c.add(e) = W_SKIP;
                            e += 1;
                            continue;
                        }
                        word!(q.b, d);
                    }
                    let full = pos == 0 && h.tag == CONST;
                    *c.add(k0) = cell
                        | (m - pos) << 16
                        | if full {
                            S_FULL
                        } else if h.tag == BVAR {
                            S_VAR
                        } else {
                            S_REST
                        } << 24;
                    *c.add(k0 + 1) = sig(r);
                    *c.add(k0 + 2) = h.a;
                    *c.add(k0 + 3) = if full { self.one_list(h.b) } else { 0 };
                    if !full {
                        word!(y, d)
                    }
                }
                LAM | PI => {
                    *c.add(e) = cell | 2 << 16 | S_BIND << 24;
                    *c.add(e + 1) = sig(r);
                    *c.add(e + 2) = 0;
                    *c.add(e + 3) = 0;
                    e += 4;
                    word!(r.b, d + 1);
                    word!(r.a, d);
                }
                _ => return 0,
            }
        }
        *c.add(last) |= 1 << 31;
        *c.add(o) = GEN | da << 8;
        // one argument: C.{ls} #k
        if n == 1 && *c.add(o + 1) >> 16 & 0x7fff == 1 && *c.add(o + 5) & 3 == W_ARG {
            let (s, h, l, k) = (*c.add(o + 2), *c.add(o + 3), *c.add(o + 4), *c.add(o + 5) >> 2);
            put!(0 ONE, 1 s, 2 h, 3 l, 4 k);
            return o + 5;
        }
        e
    }
    /// The levels l of the pattern under the levels of the head numbered env = the levels m, by the complete
    /// comparison.
    #[inline(never)]
    unsafe fn one_env(&mut self, z: *mut M4, key: u64, l: u32, env: u32, m: u32) -> bool {
        // 0: the constant has no stamp (`see_const`): nobody knows its levels
        if l & L_LP != 0 && env == 0 {
            return false;
        }
        let s = if l & L_LP == 0 { 0 } else { (*addr_of!(HEADS)).0[env as usize & ((1 << HEADB) - 1)].0[24] };
        let n = l & !(L_LP | L_SORT);
        let ok = if l & L_SORT != 0 {
            let n = self.lv.sub_level(n, s);
            n == m || self.lv.eq(n, m)
        } else {
            let n = self.lv.sub_list(n, s);
            n == m || self.lv.eq_lists(n, m)
        };
        if ok {
            *z = M4 { key, c: m, d: 0 }
        }
        ok
    }
    #[inline(always)]
    unsafe fn one_levels(&mut self, l: u32, env: u32, m: u32) -> bool {
        if l == m {
            return true;
        } // the same list without parameters
        let key = l as u64 | (env as u64) << 32;
        let z = (addr_of_mut!(ENVM) as *mut M4).add(_mm_crc32_u64(0, key) as usize & ((1 << MB) - 1));
        (*z).key == key && (*z).c == m || self.one_env(z, key, l, env, m)
    }
    /// The pattern p, no variable of its own scope open, under the levels of the head env = the node t.
    #[inline(never)]
    unsafe fn one_closed(&mut self, p: u32, env: u32, t: u32) -> bool {
        let key = p as u64 | (env as u64) << 32;
        let z = (addr_of_mut!(LEVM) as *mut M4).add(_mm_crc32_u64(0, key) as usize & ((1 << LB) - 1));
        if (*z).key == key && (*z).c == t {
            return true;
        }
        let mut left = 500;
        if !self.one_same(p, env, t, &mut left) {
            return false;
        }
        if is_file(p) && is_file(t) {
            *z = M4 { key, c: t, d: 0 }
        }
        true
    }
    unsafe fn one_same(&mut self, p: u32, env: u32, t: u32, left: &mut u32) -> bool {
        if *left == 0 {
            return false;
        }
        *left -= 1;
        let (x, y) = (nd(p), nd(t));
        if x.flags & F_LP == 0 {
            return p == t;
        }
        if x.tag != y.tag {
            return false;
        }
        match x.tag {
            APP | LAM | PI => self.one_same(x.a, env, y.a, left) && self.one_same(x.b, env, y.b, left),
            SORT => self.one_levels(x.a | L_LP | L_SORT, env, y.a),
            CONST => {
                x.a == y.a && {
                    let l = self.one_list(x.b);
                    self.one_levels(l, env, y.b)
                }
            }
            _ => false,
        }
    }
    /// The program of the domain a of f, for the type t of a variable, read e binders further in.
    #[inline(always)]
    pub(super) unsafe fn one_sided<const Z: bool>(&mut self, f: u32, a: u32, t: u32, e: u32) -> bool {
        self.one1::<Z>(f, a, t, e) || self.one_again::<Z>(f, a, t, e)
    }
    #[cold]
    #[inline(never)]
    unsafe fn one_again<const Z: bool>(&mut self, f: u32, a: u32, t: u32, e: u32) -> bool {
        let u = peel(t);
        u != t && self.one1::<Z>(f, a, u, e)
    }
    #[inline(always)]
    unsafe fn one1<const Z: bool>(&mut self, f: u32, a: u32, t: u32, e: u32) -> bool {
        let tab = addr_of!(PROG) as *const [u32; 2];
        let mut i = _mm_crc32_u32(0, a) as usize & ((1 << PB) - 1);
        let o = loop {
            let z = *tab.add(i);
            if z[0] == a {
                break z[1];
            }
            if z[0] == 0 {
                if !is_file(a) {
                    return false;
                }
                break self.one_compile(a);
            } // programs outlive the engine's nodes
            i = (i + 1) & ((1 << PB) - 1);
        };
        let c = (addr_of!(OC) as *const u32).add(o as usize);
        let (h, w) = (*c, *c.add(1));
        let env = || *stamp(nd(f).head);
        let arg = |k: u32| {
            let (mut x, mut k) = (f, k);
            while k != 0 {
                x = nd(x).a;
                k -= 1
            }
            nd(x).b
        };
        match h & 255 {
            ID => t == w,
            VAR => lift::<Z>(arg(w), t, e, 0),
            ONE => {
                let r = nd(t);
                let q = nd(r.head);
                sig(r) == w
                    && q.a == *c.add(2)
                    && q.tag == CONST
                    && self.one_levels(*c.add(3), env(), q.b)
                    && lift::<Z>(arg(*c.add(4)), r.b, e, 0)
            }
            GEN => self.one_run::<Z>(f, t, e, c),
            CON => {
                let r = nd(t);
                r.tag == CONST && r.a == w && self.one_levels(*c.add(2), env(), r.b)
            }
            SRT => {
                let r = nd(t);
                r.tag == SORT && self.one_levels(w, env(), r.a)
            }
            LEV => self.one_closed(w, env(), t),
            _ => false,
        }
    }
    #[inline(always)]
    unsafe fn one_run<const Z: bool>(&mut self, f: u32, t: u32, e: u32, c: *const u32) -> bool {
        let s = addr_of_mut!(CELLS) as *mut u32;
        *s.add(TOP) = t;
        {
            let (mut k, mut x, mut q) = (*c >> 8 & 255, f, s);
            while k != 0 {
                let r = nd(x);
                *q = r.b;
                x = r.a;
                q = q.add(1);
                k -= 1
            }
        }
        let env = *stamp(nd(f).head);
        let mut pc = c.add(1);
        loop {
            let z = *pc;
            let mut x = *s.add((z & 0xffff) as usize);
            let r = nd(x);
            let mut m = z >> 16 & 255;
            let kind = z >> 24 & 3;
            if kind == S_VAR {
                if (r.nargs as u32) < m {
                    return false;
                }
            } else if sig(r) != *pc.add(1) {
                return false;
            }
            if kind == S_FULL {
                let q = nd(r.head);
                if q.a != *pc.add(2) || q.tag != CONST || !self.one_levels(*pc.add(3), env, q.b) {
                    return false;
                }
            }
            pc = pc.add(4);
            macro_rules! word {
                ($y:expr) => {{
                    let (y, w) = ($y, *pc);
                    pc = pc.add(1);
                    if w & 3 == W_ARG {
                        if !lift::<Z>(*s.add((w >> 2) as usize), y, e, 0) {
                            return false;
                        }
                    } else if w & 3 == 0 {
                        if w != y {
                            return false;
                        }
                    } else {
                        match w >> 2 & 3 {
                            1 => {}
                            2 => *s.add((w >> 4) as usize) = y,
                            3 => {
                                if !lift::<Z>(*s.add((w >> 4 & 63) as usize), y, e, w >> 12) {
                                    return false;
                                }
                            }
                            _ => {
                                let p = *pc;
                                pc = pc.add(1);
                                if !self.one_closed(p, env, y) {
                                    return false;
                                }
                            }
                        }
                    }
                }};
            }
            if kind == S_BIND {
                word!(r.b);
                word!(r.a)
            } else {
                while m != 0 {
                    let r = nd(x);
                    x = r.a;
                    word!(r.b);
                    m -= 1
                }
                if kind != S_FULL {
                    word!(x)
                }
            }
            if z >> 31 != 0 {
                return true;
            }
        }
    }
}
/// c = t with its variables from d on read e further in. Z: e may be 0 or negative (modulo 2^32); else it is from 1.
#[inline(always)]
pub(super) unsafe fn lift<const Z: bool>(c: u32, t: u32, e: u32, d: u32) -> bool {
    if Z && e | d == 0 {
        return c == t;
    } // the same place
    let s = nd(t);
    if s.range == 0 {
        return c == t;
    }
    if s.tag == BVAR {
        let i = s.a.wrapping_add(e).wrapping_sub(d);
        return s.a >= d && (i as usize) < BVS && c == *(addr_of!(BV) as *const u32).add(i as usize);
    }
    let k = e.wrapping_add(1 << 13);
    if (k >> 14 | d >> 6) != 0 {
        return false;
    } // the key would not hold them
    let key = c as u64 | (t as u64) << 32;
    let by = k | d << 26;
    let z = (addr_of_mut!(LIFM) as *mut M4).add(_mm_crc32_u64(by as u64, key) as usize & ((1 << MB) - 1));
    if (*z).key == key && (*z).c == by {
        return true;
    }
    lift_slow(z, c, t, e, d)
}
#[inline(never)]
unsafe fn lift_slow(z: *mut M4, c: u32, t: u32, e: u32, d: u32) -> bool {
    WALKS = WALKS.wrapping_add(1);
    let walk = WALKS; // a pair met before in this walk is not walked again
    if walk == 0 {
        for v in (*addr_of_mut!(LSN)).iter_mut() {
            *v = (0, 0, 0, 0)
        }
    }
    let st = addr_of_mut!(LST) as *mut (u32, u32, u32);
    let seen = addr_of_mut!(LSN) as *mut (u32, u32, u32, u32);
    let (mut sp, mut left) = (0usize, 4000u32);
    let shift = e.wrapping_sub(d);
    let (mut x, mut y, mut q) = (c, t, 0u32);
    loop {
        // y has a variable open that is not bound inside
        let (mut r, mut s) = (nd(x), nd(y));
        if sig(r) != sig(s) || s.nargs == NARGS_MAX || s.range == RANGE_MAX || r.range == RANGE_MAX {
            return false;
        }
        let mut m = s.nargs as u32;
        if m + 3 > left || sp + m as usize + 3 > 1024 {
            return false;
        }
        left -= m + 1;
        macro_rules! sub {
            ($u:expr, $w:expr, $q:expr) => {{
                // $u in c against $w in t
                let (u, w, q) = ($u, $w, $q);
                let k = nd(w);
                if k.range as u32 <= q {
                    if u != w {
                        return false;
                    }
                } else if k.tag == BVAR {
                    let i = nd(u);
                    if i.tag != BVAR || k.a < q + d || i.a < q || i.a != k.a.wrapping_add(shift) {
                        return false;
                    }
                } else {
                    let v = seen.add((number_of(u ^ w << 1) & 255) as usize);
                    let key = (u, w, q, walk);
                    if *v != key {
                        *v = key;
                        *st.add(sp) = (u, w, q);
                        sp += 1
                    }
                }
            }};
        }
        while m != 0 && s.range as u32 > q {
            sub!(r.b, s.b, q);
            x = r.a;
            y = s.a;
            r = nd(x);
            s = nd(y);
            m -= 1
        }
        if s.range as u32 <= q {
            if x != y {
                return false;
            }
        } else {
            match s.tag {
                BVAR => sub!(x, y, q),
                LAM | PI => {
                    if r.tag != s.tag {
                        return false;
                    }
                    sub!(r.b, s.b, q + 1);
                    sub!(r.a, s.a, q)
                }
                PROJ => {
                    if r.tag != PROJ || r.a != s.a || r.b != s.b {
                        return false;
                    }
                    sub!(r.c, s.c, q)
                }
                _ => return false,
            }
        }
        if sp == 0 {
            break;
        }
        sp -= 1;
        (x, y, q) = *st.add(sp);
    }
    if is_file(c) && is_file(t) {
        *z = M4 { key: c as u64 | (t as u64) << 32, c: e.wrapping_add(1 << 13) | d << 26, d: 0 }
    }
    true
}

impl Kernel {
    /// The type of a spine whose head is a variable of the context (`dom`: what that type wants, the function's domain;
    /// there the head may be a lambda too): a node t of the file and a shift e: the type is t with its variables read e
    /// further in (modulo 2^32). (0, 0): not in sight. Only written Pis and lambdas are passed, and t must use none of
    /// the m binders passed, so what the arguments are does not matter. The mask names too many variables or just the
    /// right ones.
    #[inline(always)]
    fn place(&self, r: &Rec, id: u32, dom: bool) -> (u32, u32) {
        let (hd, m) = if r.tag == APP { (r.head, r.nargs as u32) } else { (id, 0) };
        let h = nd(hd);
        let (mut t, e, tag);
        if h.tag == BVAR {
            let top = self.cl.chain.len();
            if h.a as usize >= top {
                return (0, 0);
            }
            t = self.cl.cells[self.cl.chain[top - 1 - h.a as usize] as usize].dom;
            e = (h.a + 1).wrapping_sub(m);
            tag = PI;
        } else if dom && h.tag == LAM {
            t = hd;
            e = 0u32.wrapping_sub(m);
            tag = LAM;
        } else {
            return (0, 0);
        }
        if m >= NARGS_64 as u32 {
            return (0, 0);
        } // more bits than the mask has, or a full `nargs`
        for _ in 0..m {
            let p = nd(t);
            if p.tag != tag {
                return (0, 0);
            }
            t = p.b
        }
        if dom {
            let p = nd(t);
            if p.tag != tag {
                return (0, 0);
            }
            t = p.a
        }
        if nd(t).mask & ((1u64 << m) - 1) != 0 || !is_file(t) {
            return (0, 0);
        }
        (t, e)
    }
    /// n is an APP of the file, its function and its argument (no lambda, no `let`) are well typed in the present
    /// context. True: the argument has the type the function wants. For the pairs in which at least one side is no
    /// constant applied: the type of one side is a node of the context's, that of the other a pattern under its spine,
    /// or such a node too.
    #[inline(never)]
    pub fn pair_more(&mut self, n: u32) -> bool {
        let r = nd(n);
        let x = nd(r.b);
        if r.tag != APP || x.tag != APP && x.tag != CONST && x.tag != BVAR {
            return false;
        }
        let known = x.tag != BVAR && x.c != 0;
        if r.c != 0 {
            if known || x.tag == CONST {
                return false;
            } // asked when it was read
            let (t, e) = self.place(x, r.b, false);
            if t == 0 {
                return false;
            }
            #[cfg(audit)]
            self.audit_where(r.b, false, t, e);
            let a = nd(nd(r.a).c).a;
            let yes = unsafe { self.one_sided::<true>(r.a, a, t, e) };
            #[cfg(audit)]
            self.audit_more(r.a, a, t, e, yes);
            return yes;
        }
        let (d, e) = self.place(nd(r.a), r.a, true);
        if d == 0 {
            return false;
        }
        #[cfg(audit)]
        self.audit_where(r.a, true, d, e);
        if known {
            let yes = unsafe { self.one_sided::<true>(r.b, x.c, d, e) };
            #[cfg(audit)]
            self.audit_more(r.b, x.c, d, e, yes);
            return yes;
        }
        if x.tag == CONST {
            return false;
        }
        let (t, i) = self.place(x, r.b, false);
        if t == 0 {
            return false;
        }
        #[cfg(audit)]
        self.audit_where(r.b, false, t, i);
        let by = i.wrapping_sub(e);
        let yes = unsafe { lift::<true>(d, t, by, 0) };
        #[cfg(audit)]
        {
            if yes {
                self.audit_both(d, e, t, i)
            }
            self.audit_more(0, d, t, by, yes);
        }
        yes
    }
}

/// The judge of what is asked here, in the audit build only: terms built by plain substitution, compared node by node.
#[cfg(audit)]
use super::audit::cross;
#[cfg(audit)]
impl Kernel {
    /// is the pattern p under the spine f (f 0: the node p itself) the node t with its variables moved by e? Every yes
    /// is judged, and wrong questions are asked with it: the shift off by one, a node of another question, one subterm
    /// of the spine changed, the spine of another question.
    pub(super) fn audit_more(&mut self, f: u32, p: u32, t: u32, e: u32, yes: bool) {
        if self.audit_skip() {
            return;
        }
        if yes {
            self.audit_shifted(f, p, t, e)
        }
        let c = cross();
        c.more += 1;
        c.more_yes += yes as u64;
        if c.more > 200_000 && c.more % 64 != 0 {
            return;
        }
        let old = c.mlast.clone();
        let mut qs = vec![(f, p, t, e.wrapping_add(1)), (f, p, t, e.wrapping_sub(1))];
        for &(g, q, u, i) in &old {
            qs.extend([(f, p, u, i), (f, p, u, e), (g, q, t, e)]);
            if g != 0 && f != 0 && nd(g).head == nd(f).head && nargs(g) == nargs(f) {
                qs.push((g, p, t, e))
            }
        }
        if f != 0 {
            for _ in 0..4 {
                let g = self.judge_tweak_arg(f);
                qs.push((g, p, t, e))
            }
        }
        for (g, q, u, i) in qs {
            if (g, q, u, i) == (f, p, t, e) {
                continue;
            }
            cross().moved += 1;
            let y = unsafe {
                if g == 0 {
                    lift::<true>(q, u, i, 0)
                } else {
                    self.one_sided::<true>(g, q, u, i)
                }
            };
            if y {
                cross().moved_yes += 1;
                self.audit_shifted(g, q, u, i)
            }
        }
        if old.len() < 4 {
            cross().mlast.push((f, p, t, e))
        } else {
            let i = self.judge_dice() as usize % 4;
            cross().mlast[i] = (f, p, t, e)
        }
    }
    /// Both sides built: the variable i of the present place is the cell 1000 + i, whatever the shift.
    fn audit_shifted(&mut self, f: u32, p: u32, t: u32, e: u32) {
        cross().judged += 1;
        let a = if f == 0 {
            self.audit_place(p, 0)
        } else {
            let (h, args) = self.spine(f);
            let args: Vec<u32> = args.iter().map(|&x| self.audit_place(x, 0)).collect();
            let ps = self.lv.params(inf(nd(h).a).up).to_vec();
            let t = self.inst_levels(p, &ps, nd(h).b);
            self.instantiate_rev(t, &args)
        };
        let b = self.audit_place(t, e);
        let (a, b) = (self.audit_peel(a), self.audit_peel(b));
        if !self.judge_same(a, b) {
            limit(&format!(
                "AUDIT: pair: moved: yes to different terms: f {f} p {p} t {t} e {}: {} and {}",
                e as i32,
                self.judge_show(a, 6),
                self.judge_show(b, 6)
            ));
        }
    }
    /// two nodes, each with a shift of its own, are one term: judged from the four numbers `place` gave, not from the
    /// one shift that was asked.
    pub(super) fn audit_both(&mut self, d: u32, e: u32, t: u32, i: u32) {
        if self.audit_skip() {
            return;
        }
        let (a, b) = (self.audit_place(d, e), self.audit_place(t, i));
        cross().both += 1;
        let (a, b) = (self.audit_peel(a), self.audit_peel(b));
        if !self.judge_same(a, b) {
            limit(&format!(
                "AUDIT: pair: both: node {d} shift {} and node {t} shift {}: {} and {}",
                e as i32,
                i as i32,
                self.judge_show(a, 6),
                self.judge_show(b, 6)
            ))
        }
    }
    /// what `place` answers for the spine x (node t, shift e), against the type built step by step: the variable's type
    /// or the lambda itself, one binder after the other filled with the argument.
    pub(super) fn audit_where(&mut self, x: u32, dom: bool, t: u32, e: u32) {
        if self.audit_skip() {
            return;
        }
        cross().placed += 1;
        let (h, args) = self.spine(x);
        let r = *nd(h);
        let (mut ty, tag) = if r.tag == LAM {
            (self.audit_place(h, 0), LAM)
        } else {
            let top = self.cl.chain.len();
            let d = self.cl.cells[self.cl.chain[top - 1 - r.a as usize] as usize].dom;
            (self.audit_place(d, r.a + 1), PI)
        };
        for &y in &args {
            if nd(ty).tag != tag {
                limit("AUDIT: pair: place: no binder left")
            }
            let y = self.audit_place(y, 0);
            ty = self.instantiate_rev(nd(ty).b, &[y]);
        }
        if dom {
            if nd(ty).tag != tag {
                limit("AUDIT: pair: place: no domain")
            }
            ty = nd(ty).a
        }
        let b = self.audit_place(t, e);
        if b != ty {
            limit(&format!(
                "AUDIT: pair: place: spine {x} node {t} shift {}: {} and {}",
                e as i32,
                self.judge_show(ty, 6),
                self.judge_show(b, 6)
            ))
        }
    }
    fn audit_place(&mut self, n: u32, e: u32) -> u32 {
        let k = self.ex.loose(n);
        if k == 0 {
            return n;
        }
        let s = self.mk_sort(0);
        let vs: Vec<u32> = (0..k).rev().map(|i| self.mk_cell(s, (1000 + i as i32 + e as i32) as u32, 0)).collect();
        self.instantiate_rev(n, &vs)
    }
    /// n with the definitions of `peel` opened everywhere, on built terms: a definition whose body, after as many
    /// lambdas as there are arguments, is one of them or closed without levels.
    pub(super) fn audit_peel(&mut self, n: u32) -> u32 {
        self.audit_peel_in(n, &mut IdMap::default())
    }
    fn audit_peel_in(&mut self, n: u32, memo: &mut IdMap<u32, u32>) -> u32 {
        if let Some(&m) = memo.get(&n) {
            return m;
        }
        let r = *nd(n);
        let m = match r.tag {
            APP => {
                let (h, args) = self.spine(n);
                let hr = *nd(h);
                let mut out = 0;
                if hr.tag == CONST && inf(hr.a).kind == K_DEF {
                    let mut v = inf(hr.a).value;
                    let mut k = 0;
                    while k < args.len() && nd(v).tag == LAM {
                        v = nd(v).b;
                        k += 1
                    }
                    let b = nd(v);
                    if k == args.len() {
                        if b.tag == BVAR {
                            out = args[k - 1 - b.a as usize]
                        } else if self.ex.loose(v) == 0 && b.tag != LAM && b.flags & F_LP == 0 {
                            out = v
                        }
                    }
                }
                if out != 0 {
                    self.audit_peel_in(out, memo)
                } else {
                    let h = self.audit_peel_in(h, memo);
                    let v: Vec<u32> = args.iter().map(|&a| self.audit_peel_in(a, memo)).collect();
                    self.mk_apps(h, &v)
                }
            }
            LAM => {
                let a = self.audit_peel_in(r.a, memo);
                let b = self.audit_peel_in(r.b, memo);
                self.mk_lam(a, b)
            }
            PI => {
                let a = self.audit_peel_in(r.a, memo);
                let b = self.audit_peel_in(r.b, memo);
                self.mk_pi(a, b)
            }
            LET => {
                let a = self.audit_peel_in(r.a, memo);
                let b = self.audit_peel_in(r.b, memo);
                let c = self.audit_peel_in(r.c, memo);
                self.mk_let(a, b, c)
            }
            PROJ => {
                let c = self.audit_peel_in(r.c, memo);
                self.mk_proj(r.a, r.b, c)
            }
            _ => n,
        };
        memo.insert(n, m);
        m
    }
}
