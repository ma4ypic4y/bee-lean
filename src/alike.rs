//! One check for all copies of a term. A node that is new to the walk is not entered when an earlier one, or the same
//! one in another context, was entered before and is the same term up to a map of its variables that respects their
//! types and their `let` values.
//!
//! **Why that is enough.** Let n0 be well typed in the context G0, and let s map the variables of n0, those that their
//! types and values name, and so on, to variables of G, so that s(n0) = n, the type of s(x) is s(the type of x), and
//! where x is a `let` with the value v, s(x) is one with the value s(v). Then n is well typed in G: the derivation the
//! walk found for n0 looks at no other variable, no rule has "x and y differ" as a premise, and so s goes through every
//! rule of it. No unique typing, no injectivity of function types. Nothing is learned about the type of n but that n has
//! one: what a place expects is asked again at every place, as with a stamp.
//!
//! A hash finds the candidate and decides nothing. `known` decides, by the numbers of the shapes (`shape.rs`: whole
//! keys) and by a map it makes; no is always safe, for then the node is walked.
//!
//! Conditions (SEEN: planted errors, by the names in `brk`):
//! 1. The map is a function: a variable met twice goes to the same one (`map`). It need not be one to one. Where it keeps the
//!    order of the variables it is two words, the i-th lowest bit to the i-th lowest, and a type fits when its variables have
//!    the same ranks on both sides (`ranks-new`) and those that were there keep theirs (`ranks-old`).
//! 2. The types agree under the map, and so on through the variables they name (`types`).
//! 3. A `let` variable goes to a `let` variable (`let-plain`) with the same value (`let-value`), and a plain one to a plain
//!    one (`plain-let`). By the argument above a plain one could go to either, for less was used of it than is there; but
//!    the value may be a number that Lean's kernel refuses, and then nobody would look at it (`look.rs`).
//! 4. The loop ends early only where both contexts are the same cells from here on and all variables that are left go to
//!    themselves (`rest`), compared as numbers (`wrap`): then so do all that their types name.
//! 5. Two nodes are one shape: equal numbers (`shape`), which a node without one never has (`shape.rs`); closed ones only
//!    when they are one node (`closed`); at most `VARS` variables (`count32`), distances up to 255 (`far`), and up to 63 in
//!    the two words (`out`); no node with F_WIDE, whose mask says too much (`wide-root`, `wide`), and no node of the engine.
//! 6. Levels are the same as written, and the root has asked that all parameters below it are declared.
//!
//! What this needs from the rest of the program:
//! 7. **An entry stands before the walk of its node is over.** Inside that walk nobody finds it: what is asked for there
//!    is a part of the node, and a copy is as large as the node. A walk that ends badly ends the run. Whoever goes on
//!    after a refusal, wipes the stamps, or takes back a constant that a walk has seen calls `forget`: a second try that
//!    does not lets forged files through (`retry`). A walk that begins after one that did not end ends the run, exit 2
//!    (`walk.rs`, `root`).
//! 8. The nodes named here are of the file and stay to the end of the run (`Facts::done`), contexts hold nodes of the file
//!    only (`Clos::push`), and cells are never given out twice (`clo.rs`): so an entry means tomorrow what it means today. The
//!    builds that test look at each root, each cell and each node that is dropped.
//! 9. A constant that a walk has seen stays as it is. `Env::remove` takes away only what no walk began after: a block's
//!    own types before their constructors' types are walked, recursors behind the last walk of the block, and copies of
//!    containers, whose names no file can write (`inductive.rs`). The builds that test ask for it (`taken_back`).
//! 10. A node of the file has its hash (`hash_of`) before a root above it is walked. Not a matter of right and wrong: a node with
//!    another hash is not found, or found and compared for nothing.
use crate::clo::*;
use crate::heap::*;
use crate::kernel::{the_kernel, Kernel};
use crate::shape::{one_shape, VARS};
use std::arch::x86_64::{_mm_crc32_u32, _pext_u64};

/// By node of the file: a hash of the term, its variables told by their places alone. The reader writes it when it makes the
/// node (`read_fast.rs`, `Heap::put_file`), as `hash_of` says. What stands above the last node is what an earlier line left.
const HASH: *mut u32 = HASH_AT as *mut u32;
pub const HASH_AT: usize = 0x3a00_0000_0000;
pub const HASH_LEN: usize = by_id::<u32>(E0 as usize);
/// By hash of a node and of the type of its lowest variable: the last node entered, and the cell at that variable.
const MET: *mut [u32; 2] = MET_AT as *mut [u32; 2];
pub const MET_AT: usize = behind(HASH_AT + HASH_LEN, FAR);
const BITS: u32 = if cfg!(tiny) {
    5
} else if cfg!(audit) {
    12
} else {
    21
};
/// Behind the entries, for each place one byte of the node's hash: a node that is new reads this byte, which is in the
/// cache, and writes its entry, which nobody waits for. An entry is read where the byte is the same.
pub const TAGS: usize = 8 << BITS;
pub const MET_LEN: usize = 9 << BITS;
pub const PLACE: u32 = (1 << BITS) - 1;
/// Turns the hash of the node, so that it and the type's are not one for the other.
pub const MIX: u32 = 0x9E37_79B1;
pub const MIX_LAM: u32 = 0x85EB_CA77;
pub const MIX_PI: u32 = 0xC2B2_AE3D;
pub const HASH_BVAR: u32 = 0x5BD1_E995;
/// Nodes of less `work` are not asked for: walking them costs as much. Builds that test ask for all, but the
/// audit build keeps the number: machine code and plain version must agree on both sides of it (`walk_both.rs`).
pub const LEAST: u8 = if cfg!(any(alike_attack, alike_judge, tiny, narrow)) { 0 } else { 8 };
/// For the builds that test: the nodes before this one were asked for their hash.
#[cfg(any(audit, tiny, narrow, alike_judge, alike_attack))]
static mut HASHED: u32 = NU;
struct Map {
    /// variables by their distance from the lowest one of the node: which are there, and where each goes
    bound: [u64; 4],
    to: [u8; 256],
}
static mut MAP: Map = Map { bound: [0; 4], to: [0; 256] };
const ASIDE: u32 = 2;
/// Each question brings `TURNS`, each variable that `image` looks at takes one, `MOST` are kept: what the questions cost
/// stays linear in the nodes walked, also in a file where each fills the whole map before its last variable says no.
static mut LEFT: i32 = MOST;
const TURNS: i32 = 4;
const MOST: i32 = 4096;
/// A condition switched off, for the planted errors only (cfg alike_attack, BRK=name,name).
#[inline(always)]
pub fn brk(_rule: &str) -> bool {
    #[cfg(alike_attack)]
    {
        static B: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        return B
            .get_or_init(|| std::env::var("BRK").map_or(vec![], |b| b.split(',').map(|x| x.to_string()).collect()))
            .iter()
            .any(|b| b == _rule);
    }
    #[cfg(not(alike_attack))]
    false
}
/// The planted error `least`: a small open node is taken for a copy unasked. A first version of the machine code did that,
/// and no build that asks about every node could see it.
#[inline(always)]
pub fn least(n: u32) -> bool {
    cfg!(alike_attack) && nd(n).range != 0 && nd(n).work < 8 && brk("least")
}
/// Condition 9, for the builds that test: the number of walks when a constant was declared; a copy, which no
/// node of the file names, is not here.
#[cfg(any(audit, tiny, narrow, alike_judge))]
static mut DECLARED: std::collections::BTreeMap<u32, u64> = std::collections::BTreeMap::new();
#[cfg(any(audit, tiny, narrow, alike_judge))]
pub static mut WALKS: u64 = 0;
#[cfg(any(audit, tiny, narrow, alike_judge))]
pub fn declared(name: u32) {
    unsafe { (*std::ptr::addr_of_mut!(DECLARED)).insert(name, WALKS) };
}
#[cfg(any(audit, tiny, narrow, alike_judge))]
pub fn copy(name: u32) {
    unsafe { (*std::ptr::addr_of_mut!(DECLARED)).remove(&name) };
}
#[cfg(any(audit, tiny, narrow, alike_judge))]
pub fn taken_back(name: u32) {
    if unsafe { (*std::ptr::addr_of_mut!(DECLARED)).remove(&name).map_or(false, |w| w != WALKS) } {
        limit("AUDIT: a constant is taken back and a walk may have seen it")
    }
}
/// Condition 8, for the builds that test: the nodes from `first` on are dropped, and none of them was entered.
#[cfg(any(audit, tiny, narrow, alike_judge))]
pub fn none_from(first: u32) {
    if unsafe { std::slice::from_raw_parts(MET, 1 << BITS) }.iter().any(|e| e[0] >= first && is_file(e[0])) {
        limit("AUDIT: a node that was walked is dropped")
    }
}
/// Condition 7: for everybody who goes on after a walk that did not end well, wipes stamps, or takes back a constant.
pub fn forget() {
    clear(MET_AT, MET_LEN)
}
/// What the questions of a walk change, for the judges of the audit build, who walk a term more than once and walk made-up
/// terms: they put it back.
#[cfg(audit)]
pub struct State(Vec<u8>, i32);
#[cfg(audit)]
pub fn state() -> State {
    unsafe { State(std::slice::from_raw_parts(MET_AT as *const u8, MET_LEN).to_vec(), LEFT) }
}
#[cfg(audit)]
pub fn put_back(s: &State) {
    forget();
    unsafe {
        std::ptr::copy_nonoverlapping(s.0.as_ptr(), MET_AT as *mut u8, MET_LEN);
        LEFT = s.1
    }
}
#[inline(always)]
pub unsafe fn h(n: u32) -> *mut u32 {
    entry_of(HASH, n)
}
#[inline(always)]
fn two(a: u32, b: u32) -> u64 {
    a as u64 | (b as u64) << 32
}
/// The hash of a node of the file, from its record and its children's hashes. A hash decides nothing: a wrong one loses copies.
/// Nine of ten nodes are applications, and lambdas and function types most of the others: three instructions each, with a
/// factor of its own for each of the three.
#[inline(always)]
pub unsafe fn hash_of(r: &Rec) -> u32 {
    let two = |t: u32, x: u32, y: u32| _mm_crc32_u32(x.wrapping_mul(MIX).wrapping_add(t), y);
    match r.tag {
        APP => _mm_crc32_u32((*h(r.a)).wrapping_mul(MIX), *h(r.b)),
        LAM => _mm_crc32_u32((*h(r.a)).wrapping_mul(MIX_LAM), *h(r.b)),
        PI => _mm_crc32_u32((*h(r.a)).wrapping_mul(MIX_PI), *h(r.b)),
        BVAR => HASH_BVAR,
        // the number the reader's loop has at hand: the node's place in its table
        CONST => crate::heap::hash(CONST, r.a, r.b, 0) as u32,
        SORT => two(2 << 24, r.a, 0),
        LET => two(two(7 << 24, *h(r.a), *h(r.b)), *h(r.c), 0),
        PROJ => two(two(8 << 24, r.a, r.b), *h(r.c), 0),
        _ => two((r.tag as u32) << 24, r.a, r.b ^ r.c),
    }
}
#[inline(always)]
pub fn hash_node(n: u32) {
    unsafe { *h(n) = hash_of(nd(n)) }
}
/// Condition 10, for the builds that test: the nodes read since the last root have the hash that `hash_of` says. The planted
/// error `weak` puts another one there: what the numbers of the shapes alone must tell. Not an error by itself.
#[cfg(any(audit, tiny, narrow, alike_judge, alike_attack))]
pub fn hashes_stand(done: u32) {
    unsafe {
        while HASHED < done {
            let r = nd(HASHED);
            if brk("weak") {
                let two = |t: u32, x: u32, y: u32| _mm_crc32_u32(x.wrapping_mul(MIX).wrapping_add(t), y);
                *h(HASHED) = match r.tag {
                    BVAR => HASH_BVAR,
                    APP | LAM | PI => two(5 << 24, *h(r.a), *h(r.b)),
                    LET => two(two(7 << 24, *h(r.a), *h(r.b)), *h(r.c), 0),
                    PROJ => two(8 << 24, *h(r.c), 0),
                    _ => (r.tag as u32) << 24,
                }
            } else if *h(HASHED) != hash_of(r) {
                limit("AUDIT: a node of the file has not the hash that its record says")
            }
            HASHED += NU
        }
    }
}
/// n, open and stamped a moment ago with the cell k at its lowest variable, has the hash of the node of the entry `old`:
/// a node entered before, and the cell at its lowest variable. Is n a copy of it? The machine code asks here, too.
#[inline(never)]
pub unsafe extern "C" fn known(kernel: *mut Kernel, old: u64, n: u32, k: u32) -> bool {
    let kernel: &Kernel = the_kernel(kernel);
    let (n0, k0) = (old as u32, (old >> 32) as u32);
    // no entry; or nodes of the engine, which have no hash (the judge's made-up terms); or only the byte is the same
    if n0 != 0 && brk("byte") {
        return true;
    }
    if n0 == 0 || (n0 | n) >= E0 || *h(n0) != *h(n) && !brk("hash") {
        return false;
    }
    if (nd(n0).flags | nd(n).flags) & F_WIDE != 0 && !brk("wide-root") {
        return false;
    }
    let yes = kernel.image(n0, k0, n, k);
    #[cfg(audit)]
    crate::walk::walk_both::trace(&[7, old, two(n, k), yes as u64]);
    #[cfg(any(audit, alike_judge))]
    if yes {
        kernel.judge_copy(n0, k0, n, k)
    }
    yes
}
impl Kernel {
    /// n, stamped a moment ago with the cell k at its lowest variable, was not walked before in this form. False: it is
    /// the image of a node that was. `LKE_A_COPY` in walk_app.rs does the same but for the call of `known`.
    #[inline(always)]
    pub fn unlike(&self, n: u32, r: &Rec, k: u32) -> bool {
        if least(n) {
            return false;
        }
        if r.work < LEAST || r.range == 0 {
            return true;
        }
        unsafe {
            let x = *h(n);
            let d = *h(self.cl.cells.get_unchecked(k as usize).dom);
            let i = _mm_crc32_u32(x.wrapping_mul(MIX), d);
            let (e, tag) = (&mut *MET.add((i & PLACE) as usize), &mut *((MET_AT + TAGS + (i & PLACE) as usize) as *mut u8));
            if *tag != x as u8 {
                *tag = x as u8;
                *e = [n, k];
                return true;
            }
            let old = *e;
            *e = [n, k];
            // an empty entry is node 0; that the hashes are the same is asked there, too
            !known(self as *const Kernel as *mut Kernel, two(old[0], old[1]), n, k)
        }
    }
    #[inline(always)]
    unsafe fn image(&self, n0: u32, k0: u32, n: u32, k: u32) -> bool {
        let (q, r) = (nd(n0), nd(n));
        let (low0, low) = (q.mask.trailing_zeros(), r.mask.trailing_zeros());
        let (t0, t) = (q.mask >> (low0 & 63), r.mask >> (low & 63));
        // the same cell at the lowest variable and the others as far from it: each variable goes to itself
        if (k0 == k || brk("here-cell"))
            && (q.flags & F_WIDE == 0 || brk("here-wide"))
            && (t0 == t || brk("here-mask"))
            && (r.mask.count_ones() <= VARS || brk("here-count"))
        {
            return n0 == n || brk("here-shape") || self.same_shape(n0, n);
        }
        if n0 != n && !self.like(n0, n, q, r) {
            return false;
        }
        let mut left = (LEFT + TURNS).min(MOST);
        #[cfg(any(audit, tiny, narrow, alike_judge))]
        let mut again = left;
        let mut yes = self.in_order(k0, t0, t, low, &mut left);
        #[cfg(any(audit, tiny, narrow, alike_judge))]
        if yes < ASIDE && (yes == 1) != self.image_in(n0, k0, n, r, &mut again) {
            limit("AUDIT: a copy: the short loop and the general one answer otherwise")
        }
        if yes == ASIDE {
            // the turns that were taken are paid for
            yes = self.image_in(n0, k0, n, r, &mut left) as u32
        }
        LEFT = left.max(0);
        yes == 1
    }
    /// `image_in` where the map keeps the order of the variables and all lie within 64 of the lowest one: then two words are
    /// the map. `t0` has the variables of the first context that matter and were not looked at, `t` those they go to, the
    /// i-th lowest to the i-th lowest. 0: no, 1: yes, `ASIDE`: a variable lies further out, or the map would have to turn
    /// two variables round or send two to one; ask `image_in`.
    #[inline(always)]
    unsafe fn in_order(&self, k0: u32, mut t0: u64, mut t: u64, low: u32, left: &mut i32) -> u32 {
        let base = self.cl.chain.len() - 1 - low as usize;
        let cells = &self.cl.cells;
        let (mut c0, mut at) = (k0, 0u32);
        // innermost first; a type names only variables further out, so one that was looked at never comes again
        loop {
            *left -= 1;
            if *left < 0 {
                return 0;
            }
            let (i0, i) = (t0.trailing_zeros(), t.trailing_zeros());
            if i0 != at {
                c0 = further(cells.as_ptr(), c0, i0 - at);
                at = i0
            }
            if i as usize > base {
                if cfg!(any(audit, tiny, narrow, alike_judge)) {
                    limit("AUDIT: a copy: a mask points outside the context")
                }
                return 0;
            }
            let c = self.cl.chain[base - i as usize];
            // the same cells from here on, and all variables that are left go to themselves
            if c0 == c && (t0 >> i0 == t >> i || brk("rest")) {
                return 1;
            }
            t0 &= t0 - 1;
            t &= t - 1;
            let (a, b) = (cells.get_unchecked(c0 as usize), cells.get_unchecked(c as usize));
            if !brk("types") {
                let in_ = brk("type-both-in") as u32;
                let x = self.type_fits(a.dom, i0 + 1 - in_, b.dom, i + 1 - in_, &mut t0, &mut t);
                if x != 1 {
                    return x;
                }
            }
            // a plain variable is no pattern for a `let`
            if a.val == 0 && b.val != 0 && !brk("plain-let") {
                return 0;
            }
            // what was used of a `let` must be there again
            if a.val != 0 {
                if b.val == 0 {
                    if !(brk("let-plain") || brk("let")) {
                        return 0;
                    }
                } else if !(brk("let-value") || brk("let")) {
                    let x = self.type_fits(a.val, i0 + 1, b.val, i + 1 - brk("value-one-in") as u32, &mut t0, &mut t);
                    if x != 1 {
                        return x;
                    }
                }
            }
            if t0 == 0 {
                return 1;
            }
        }
    }
    /// The types (or values) s and t of the cells before x and y are one shape, and the map takes the variables of s to those of
    /// t: so ranks among all that are left tell, those that were there and those that s and t bring.
    #[inline(always)]
    unsafe fn type_fits(&self, s: u32, x: u32, t: u32, y: u32, t0: &mut u64, t1: &mut u64) -> u32 {
        let (r, q) = (nd(s), nd(t));
        if (r.flags | q.flags) & F_WIDE != 0 && !brk("wide") || s | t >= E0 {
            return 0;
        }
        if s != t && !self.like(s, t, r, q) {
            return 0;
        }
        if r.mask == 0 {
            return 1;
        }
        if (r.mask.leading_zeros() < x || q.mask.leading_zeros() < y && !brk("out-one-side")) && !brk("out") {
            return ASIDE;
        }
        let (v0, v) = (r.mask << (x & 63), q.mask << (y & 63));
        let (all0, all) = (*t0 | v0, *t1 | v);
        if _pext_u64(v0, all0) != _pext_u64(v, all) && !brk("ranks-new")
            || _pext_u64(*t0, all0) != _pext_u64(*t1, all) && !brk("ranks-old")
        {
            return ASIDE;
        }
        (*t0, *t1) = (all0, all);
        1
    }
    /// Two nodes that are not one: have they one shape (condition 5)?
    #[inline(always)]
    unsafe fn like(&self, s: u32, t: u32, r: &Rec, q: &Rec) -> bool {
        let c = r.mask.count_ones();
        if c == 0 && q.mask == 0 && brk("closed") {
            return true;
        }
        c == q.mask.count_ones()
            && c != 0
            && (c <= VARS || brk("count32"))
            && (*h(s) == *h(t) || brk("hash"))
            && (brk("shape") || self.same_shape(s, t))
    }
    /// Two open nodes of the file, not one: have they one shape?
    #[inline(always)]
    unsafe fn same_shape(&self, s: u32, t: u32) -> bool {
        let (r, q) = (nd(s), nd(t));
        if r.tag == BVAR || q.tag == BVAR {
            return r.tag == q.tag;
        }
        one_shape(s, t, self.facts.done) || brk("none") && crate::shape::alone(s) && crate::shape::alone(t)
    }
    #[cold]
    #[inline(never)]
    unsafe fn image_in(&self, n0: u32, k0: u32, n: u32, r: &Rec, left: &mut i32) -> bool {
        let m = &mut *std::ptr::addr_of_mut!(MAP);
        m.bound = [0; 4];
        let low = r.mask.trailing_zeros();
        if !self.same(m, n0, 0u32.wrapping_sub(nd(n0).mask.trailing_zeros()), n, 0u32.wrapping_sub(low)) {
            return false;
        }
        // the variables that matter, innermost first; a type names only variables further out
        let base = self.cl.chain.len() - 1 - low as usize;
        let cells = &self.cl.cells;
        let (mut c0, mut at) = (k0, 0usize);
        for w in 0..4 {
            let mut done = 0u64;
            loop {
                let v = m.bound[w] & !done;
                if v == 0 {
                    break;
                }
                *left -= 1;
                if *left < 0 {
                    return false;
                }
                let i = v.trailing_zeros() as usize;
                done |= !0 >> (63 - i);
                let o = w * 64 + i;
                while at < o {
                    c0 = cells.get_unchecked(c0 as usize).next;
                    at += 1
                }
                let t = m.to[o] as usize;
                if t > base {
                    if cfg!(any(audit, tiny, narrow, alike_judge)) {
                        limit("AUDIT: a copy: a mask points outside the context")
                    }
                    return false;
                }
                let c = self.cl.chain[base - t];
                if c0 == c && rest(m, w, i, t as i32 - o as i32) {
                    return true;
                }
                let (a, b) = (cells.get_unchecked(c0 as usize), cells.get_unchecked(c as usize));
                if !brk("types") && !self.same(m, a.dom, o as u32 + 1, b.dom, t as u32 + 1) {
                    return false;
                }
                // a plain variable is no pattern for a `let`
                if a.val == 0 && b.val != 0 && !brk("plain-let") {
                    return false;
                }
                // what was used of a `let` must be there again
                if a.val != 0
                    && (b.val == 0 && !(brk("let-plain") || brk("let"))
                        || b.val != 0
                            && !(brk("let-value") || brk("let"))
                            && !self.same(m, a.val, o as u32 + 1, b.val, t as u32 + 1))
                {
                    return false;
                }
            }
        }
        true
    }
    /// The nodes s and t are one shape, and the map takes the variables of s to those of t. Variable i of s is at distance
    /// i + x, variable i of t at i + y.
    #[inline(always)]
    unsafe fn same(&self, m: &mut Map, s: u32, x: u32, t: u32, y: u32) -> bool {
        let (r, q) = (nd(s), nd(t));
        if (r.flags | q.flags) & F_WIDE != 0 && !brk("wide") || s | t >= E0 {
            return false;
        }
        if s != t && !self.like(s, t, r, q) {
            return false;
        }
        let (mut v, mut u) = (r.mask, q.mask);
        while v != 0 {
            let (i, j) = (v.trailing_zeros().wrapping_add(x), u.trailing_zeros().wrapping_add(y));
            v &= v - 1;
            u &= u - 1;
            if i | j > 255 && !brk("far") {
                return false;
            }
            let i = i as usize & 255;
            let b = m.bound.get_unchecked_mut(i / 64);
            let to = m.to.get_unchecked_mut(i);
            if *b >> (i % 64) & 1 == 0 {
                *b |= 1 << (i % 64);
                *to = j as u8;
            } else if *to as u32 != j && !brk("map") {
                return false;
            }
        }
        true
    }
}
/// Both contexts are the same cells from variable i of word w on. Do all variables that are left go to themselves,
/// which are d further away there? Then so do all that their types name.
#[inline(always)]
unsafe fn rest(m: &Map, w: usize, i: usize, d: i32) -> bool {
    let mut ok = true;
    for j in w..4 {
        let mut v = if j == w { m.bound[j] >> i << i } else { m.bound[j] };
        while v != 0 {
            let k = j * 64 + v.trailing_zeros() as usize;
            v &= v - 1;
            let e = m.to[k] as i32 - k as i32 - d;
            ok &= e == 0 || brk("wrap") && e % 256 == 0;
        }
    }
    ok || brk("rest")
}
/// The cell n places further out than c, n not 0: a few steps, which the compiler would unroll by eight.
#[inline(always)]
unsafe fn further(cells: *const Cell, c: u32, n: u32) -> u32 {
    let to: u64;
    std::arch::asm!(
        "2:",
        "shl {c}, {log}",
        "mov {c:e}, [{cells} + {c} + {next}]",
        "dec {n:e}",
        "jnz 2b",
        c = inout(reg) c as u64 => to, n = inout(reg) n => _, cells = in(reg) cells,
        log = const std::mem::size_of::<Cell>().trailing_zeros(), next = const std::mem::offset_of!(Cell, next),
        options(nostack, pure, readonly)
    );
    to as u32
}
const _: () = assert!(std::mem::size_of::<Cell>().is_power_of_two());
#[cfg(any(audit, alike_judge))]
#[path = "alike_judge.rs"]
mod alike_judge;
#[cfg(any(audit, alike_judge))]
pub use alike_judge::report;
