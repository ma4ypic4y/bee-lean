//! The walk that checks a term of the file: each node once in each context it can tell apart.
//!
//! No term is opened or rebuilt. The context is the stack of cells in `clo`; a node is entered again only if the cell
//! at its lowest loose variable is not the one it was entered under last (`STAMPS`, conditions 8, 9); closed nodes are
//! entered once in the run. A stamp says "well typed in this context, whatever the level parameters are, given the
//! constants declared so far", never "has the expected type" (condition 5): what a place expects is asked again at
//! every place. A failure ends the run, so a stamp may be written before the node's children are done: their ids are
//! smaller, there is no circle. A node that comes back under another cell is not entered either if the variables that
//! matter to it have the same types and values there and here (`moved`), and a node that is new altogether is not entered
//! if it is a copy of one that was (`alike.rs`).
//!
//! A type is a closure: the head constant's type under the spine's arguments, a cell's domain in the cells below it,
//! what a function type leaves. Lambdas and `let` are checked against the type they must have, so that no function type
//! is built.
//!
//! `LKE_CFG="--cfg walkonly"`: a build to count the walk alone, which believes what the engine would be asked. It never
//! answers 0. `LKE_CFG="--cfg walkstats"`: counts of visits, checks and pairs, printed after each 1,000 roots.
//!
//! Environments: whoever makes some puts `cl.stop` and `cl.etop` back when nobody needs them any more (`mark`,
//! `release`).
#![allow(unexpected_cfgs)]
use crate::clo::*;
use crate::heap::*;
use crate::info::*;
use crate::kernel::*;
use crate::level::LNode;
/// N words of the caller's frame that nobody uses, to its end. Where the stack ends is an answer ("too deep"), so a function
/// on a way that goes down by calls of itself keeps the bytes a turn that it had.
macro_rules! room {
    ($n:literal) => {
        let room = std::mem::MaybeUninit::<[u64; $n]>::uninit();
        unsafe { std::arch::asm!("/* {0} */", in(reg) room.as_ptr(), options(nostack, readonly, preserves_flags)) }
    };
}
#[path = "walk_ask.rs"]
mod walk_ask;
#[path = "walk_eq.rs"]
mod walk_eq;
#[cfg(audit)]
#[path = "walk_audit.rs"]
mod walk_audit;
#[cfg(audit)]
#[path = "walk_both.rs"]
pub mod walk_both;
#[cfg(audit)]
#[path = "walk_stamps.rs"]
mod walk_stamps;
#[cfg(audit)]
#[path = "walk_yes.rs"]
mod walk_yes;
#[path = "walk_app.rs"]
#[cfg_attr(any(audit, plainapp), allow(dead_code))]
pub(crate) mod walk_app;
use walk_ask::*;
use walk_eq::{tick, w};

/// The machine's stack must stay above this address.
static mut SP_MIN: usize = 0;
/// A term is a graph: small, and as a tree without end (`X(k+1) = X(k) -> X(k)`). A stamp stops the walk there, but
/// `level_of` keeps nothing, and a node with a variable of 64 or more does not know its lowest one, so its stamp may
/// name a cell that is another one each time. Up to so many steps of a root nobody cares; from there on every answer is
/// kept (`Kept`). Only for nodes of the file: a tree over products the engine made can still be long. That is time, not
/// an answer.
const FREE_STEPS: i32 = if cfg!(tiny) { 3 } else { 1 << 12 };
/// Steps left of this root: of `level_of` at products, and of nodes with F_WIDE that are met again.
static mut LEVELS_LEFT: i32 = 0;
static mut FAR_LEFT: i32 = 0;
/// What is kept once the steps are used up, of nodes of the file and for one root only. A key is the node and the cell
/// at its lowest loose variable, the exact one: the cell says what lies below it, so it says what each variable of the
/// node is.
/// An entry of `walked` stands before the walk of its node is over, as a stamp does. A refusal ends the run, so nobody
/// reads one whose walk failed; the judge, who goes on, begins anew (`kept_anew`, walk_yes.rs).
#[derive(Default)]
struct Kept {
    /// products: their level
    levels: IdMap<u64, LevelId>,
    /// nodes with F_WIDE that are walked
    walked: IdSet<u64>,
    /// (node, d): its lowest loose variable from d on, or NONE32
    low: IdMap<u64, u32>,
    /// the same by the plain version (`low_all`)
    #[cfg(audit)]
    low_all: IdMap<u64, u32>,
}
static mut KEPT: Option<Kept> = None;
fn kept() -> &'static mut Kept {
    unsafe { (*std::ptr::addr_of_mut!(KEPT)).get_or_insert_with(Kept::default) }
}
/// A new term is walked: its free steps are all there, and nothing is kept (it is emptied when they are used up).
fn kept_anew() {
    unsafe { (LEVELS_LEFT, FAR_LEFT) = (FREE_STEPS, FREE_STEPS) }
}
/// A walk has begun and has not ended with yes. Every failure ends the run today; whoever goes on after one calls
/// `alike::forget` and sets this back, or the next walk ends the run (`alike.rs`, condition 7).
static mut WALKING: bool = false;
const MISMATCH: &str = "a term does not have the type that is wanted";
/// What the walk's own functions answer: a failure is one word, tested in two instructions.
pub(crate) type W<T> = Result<T, Box<Stop>>;
fn no<T>(s: &str) -> W<T> {
    Err(Box::new(Stop::Reject(s.into())))
}
/// Checks of one spine that are done together; what is further in is walked before them by a call of its own.
const RUN: usize = 16;
/// What the checks of one spine share: the arguments of its function as an environment (0: not made); the application
/// whose argument was checked last, and what type it has if the walk had to find that itself (n = 0: it had not).
/// `fun`: where a lambda stands at the head, what is left of it with the arguments up to `done` in its environment (n =
/// 0: nobody knows).
#[repr(C)]
struct Spine {
    args: u32,
    done: u32,
    run: Cl,
    fun: Cl,
}

/// The place of the innermost cell in `DOWN_AT`; the cell of variable i lies i places behind it.
#[derive(Clone, Copy)]
struct Top(*const u32);

/// The stamp of a closed node.
const CLOSED: u32 = u32::MAX;

#[inline(always)]
pub fn cl(n: u32, e: u32) -> Cl {
    Cl { n, e, k: 0 }
}

/// Closed and without level parameters: the same term in every environment. Its closures get environment 0, so equal
/// ones have one id.
#[inline(always)]
fn bare(n: u32) -> bool {
    let r = nd(n);
    r.range == 0 && r.flags & F_LP == 0
}

impl Kernel {
    // ---------------------------------------------------------------------------------------- the two ways in
    /// n is a closed node of the file and may use the level parameters `up` (`Levels::params_id`). Everything the rules
    /// ask of a term is checked: constants declared, with the right number of levels; level parameters among `up`;
    /// projections, literals; types. The answer is the level of the sort n lies in: n is a type; reject otherwise.
    pub fn check_type(&mut self, n: u32, up: u32) -> R<LevelId> {
        self.root(n, up)?;
        #[cfg(not(audit))]
        let l = self.see(n).and_then(|()| self.level_of(n)).map_err(|e| *e)?;
        #[cfg(audit)]
        let l = {
            walk_both::begin();
            let l = self.see(n).and_then(|()| self.level_of(n)).map_err(|e| *e);
            self.both(n, 0, |k, n, _| k.see(n).and_then(|()| k.level_of(n)), l)?
        };
        self.done();
        #[cfg(audit)]
        {
            let s = self.mk_sort(l);
            self.audit_root(n, up, s)
        }
        Ok(l)
    }
    /// The same for a value whose type must be `ty`, which is checked already.
    pub fn check_value(&mut self, n: u32, up: u32, ty: u32) -> R<()> {
        self.root(n, up)?;
        self.ex.watch |= nd(ty).flags & F_BIG != 0;
        #[cfg(alike_attack)]
        self.retry(n, up, ty)?;
        #[cfg(not(audit))]
        self.has_type(n, cl(ty, ctx_env(0))).map_err(|e| *e)?;
        #[cfg(audit)]
        {
            walk_both::begin();
            let r = self.has_type(n, cl(ty, ctx_env(0))).map_err(|e| *e);
            self.both(n, ty, |k, n, t| k.has_type(n, cl(t, ctx_env(0))).map(|()| 0), r.map(|()| 0))?;
        }
        self.done();
        #[cfg(audit)]
        self.audit_root(n, up, ty);
        Ok(())
    }
    /// The planted error `retry`: somebody goes on after a refusal, wipes the stamps, and asks again. `retry-trap`: and
    /// puts the trap in `root` out of the way. `retry-forget`: and calls `alike::forget`, as they must.
    #[cfg(alike_attack)]
    fn retry(&mut self, n: u32, up: u32, ty: u32) -> R<()> {
        use crate::alike::brk;
        if brk("retry") && self.has_type(n, cl(ty, ctx_env(0))).is_err() {
            clear(STAMPS_AT, self.ex.nfile as usize);
            if brk("retry-trap") {
                unsafe { WALKING = false }
            }
            if brk("retry-forget") {
                crate::alike::forget()
            }
            self.cl.chain.truncate(0);
            self.root(n, up)?
        }
        Ok(())
    }
    fn root(&mut self, n: u32, up: u32) -> R<()> {
        if self.ex.loose(n) != 0 {
            return reject("loose bound variable");
        }
        let set = self.facts.lp.lpset(n);
        // written by the reader; 0: none. The flag says the same and is made another way
        if (set != 0) != (nd(n).flags & F_LP != 0) {
            limit(if cfg!(audit) {
                "AUDIT: the level parameters of a node and its flag differ"
            } else {
                "the level parameters of a node and its flag differ"
            })
        }
        if set != 0 && !self.lpset_within(set, up) {
            return reject("unknown universe level parameter");
        }
        self.ex.watch = nd(n).flags & F_BIG != 0 || self.env.big_late;
        debug_assert!(self.cl.chain.is_empty());
        self.cl.chain.truncate(0);
        self.cl.begin();
        unsafe { SP_MIN = self.stack_base - self.max_stack }
        kept_anew();
        #[cfg(any(audit, tiny, narrow, alike_judge, alike_attack))]
        crate::alike::hashes_stand(self.facts.done);
        if cfg!(any(audit, tiny, narrow, alike_judge)) && (n >= self.facts.done || !is_file(n)) {
            // `alike.rs`, condition 8
            limit("AUDIT: a root that is no node of the file or may yet be dropped")
        }
        unsafe {
            #[cfg(any(audit, tiny, narrow, alike_judge))]
            {
                crate::alike::WALKS += 1
            }
            if WALKING {
                limit("a walk begins after one that did not end")
            }
            WALKING = true
        }
        Ok(())
    }
    fn done(&mut self) {
        unsafe { WALKING = false }
        walk_eq::report();
        #[cfg(audit)]
        self.audit_report();
    }

    // ---------------------------------------------------------------------------------------- environments
    #[inline(always)]
    pub(crate) fn mark(&self) -> (u32, u32) {
        (self.cl.stop, self.cl.etop)
    }
    #[inline(always)]
    pub(crate) fn release(&mut self, m: (u32, u32)) {
        self.cl.stop = m.0;
        self.cl.etop = m.1;
    }
    /// Environment e with one more variable, the new variable 0.
    #[inline]
    pub(crate) fn extend(&mut self, e: u32, v: [u32; 2]) -> u32 {
        let o = *env(e);
        if o.off + o.len == self.cl.stop {
            // its slots are the last ones: the new one goes behind them
            let (e2, off) = self.cl.new_env(1, o.ls);
            *slot(off) = v;
            unsafe { *env_at(e2) = Env { off: o.off, len: o.len + 1, ls: o.ls, pad: 0 } }
            return e2;
        }
        let (e2, off) = self.cl.new_env(o.len + 1, o.ls);
        copy_slots(o.off, off, o.len);
        *slot(off + o.len) = v;
        e2
    }
    /// e with the variable of the context at position d, the last one, as its new variable 0. `own`: e was made by
    /// the frame that asks (its number is at or above the etop at that frame's start), so nobody else holds its
    /// number: if its slots are the last ones it is extended in place, its record's length counted up (condition 11:
    /// environment numbers are given out from etop, which inside a frame only goes up, so no other live environment
    /// has this number; the frame's etop is put back at its end and the number is dead then).
    #[inline(always)]
    fn under_own(&mut self, e: u32, d: usize, own: bool) -> u32 {
        if e == ctx_env(d) {
            return ctx_env(d + 1);
        }
        if own {
            let o = *env(e);
            if o.off + o.len == self.cl.stop && self.cl.stop as usize + 1 <= SLOTS_MAX - DEPTH {
                *slot(self.cl.stop) = *slot(d as u32);
                self.cl.stop += 1;
                unsafe { *env_at(e) = Env { off: o.off, len: o.len + 1, ls: o.ls, pad: 0 } };
                return e;
            }
        }
        self.extend(e, *slot(d as u32))
    }
    /// What a closure of the present context has to hold for a node: a variable is looked up at once.
    #[inline(always)]
    fn arg(&self, a: u32) -> [u32; 2] {
        let r = nd(a);
        if r.tag == BVAR {
            *slot(self.cl.chain.len() as u32 - 1 - r.a)
        } else {
            [a, self.cl.here()]
        }
    }
    /// The arguments of the application n, read in the present context, as an environment under the levels of its head,
    /// a constant.
    fn spine_env(&mut self, n: u32) -> W<u32> {
        let ls = self.const_sub(nd(n).head)?;
        let k = nargs(n) as u32;
        let (e, off) = self.cl.new_env(k, ls);
        // a slot is written as one word; variable i of the context lies i slots below its last one
        let here = (self.cl.here() as u64) << 32;
        let last = unsafe { (SLOTS as *const u64).add(self.cl.chain.len()).wrapping_sub(1) };
        let first = unsafe { (SLOTS as *mut u64).add(off as usize) };
        let mut to = unsafe { first.add(k as usize) };
        let mut m = nd(n);
        while to != first {
            let b = nd(m.b);
            let v = if b.tag == BVAR { unsafe { *last.wrapping_sub(b.a as usize) } } else { m.b as u64 | here };
            unsafe {
                to = to.sub(1);
                *to = v;
            }
            m = nd(m.a);
        }
        #[cfg(audit)]
        self.audit_spine(n, off);
        Ok(e)
    }
    /// The substitution of the level parameters at a constant's node, which is checked here.
    #[inline(always)]
    fn const_sub(&mut self, c: u32) -> W<u32> {
        // td is there: the constant is, and so many levels are wanted. `pair` has no substitution for a constant it has
        // not stamped: one of its tables was full
        if nd(c).c != 0 && is_file(c) && (nd(c).b == 0 || unsafe { *stamp(c) } != 0) {
            let s = self.pair_sub(c);
            #[cfg(audit)]
            if asks!(self) && self.const_sub_slow(c)? != s {
                limit(&format!("AUDIT: the substitution at the constant's node {c}"))
            }
            return Ok(s);
        }
        self.const_sub_slow(c)
    }
    #[inline(never)]
    fn const_sub_slow(&mut self, c: u32) -> W<u32> {
        let r = nd(c);
        let h = &mut w().subs[number_of(c) as usize & 0x3fff];
        if h[0] == c {
            return Ok(h[1]);
        }
        let i = inf(r.a);
        if i.kind == K_NONE {
            return no("unknown constant");
        }
        if self.lv.list(r.b).len() as u32 != i.nup {
            return no("constant given the wrong number of universe levels");
        }
        let s = self.lv.sub(i.up, r.b);
        // the table stays for the run, and a node of the engine does not (the walk is asked about the file's; the audit
        // build walks others)
        if is_file(c) {
            *h = [c, s]
        }
        Ok(s)
    }

    // ---------------------------------------------------------------------------------------- the walk
    /// Asked by every function that recurses.
    #[inline(always)]
    fn stack(&self) -> W<()> {
        if crate::engine::sp_now() < unsafe { SP_MIN } {
            return Err(Stop::Decline("too deep".into()).into());
        }
        Ok(())
    }
    /// The cell at the lowest loose variable. The mask may name a lower one that does not occur: also right, only less
    /// shared.
    #[inline(always)]
    fn key(&self, r: &Rec, top: Top) -> u32 {
        // the machine code asks the mask alone
        #[cfg(audit)]
        if (r.range == 0) != (r.mask == 0) {
            limit("AUDIT: the mask and the range of a node differ")
        }
        // and reads the domain wanted off the type of the function wherever the type of an application is known
        #[cfg(audit)]
        if r.tag == APP && r.c != 0 {
            let f = nd(r.a);
            if f.tag != APP && f.tag != CONST || f.c == 0 || nd(f.c).tag != PI {
                limit("AUDIT: the type of an application is known and that of its function is no function type")
            }
        }
        if r.range == 0 {
            return CLOSED;
        }
        let i = r.mask.trailing_zeros();
        #[cfg(audit)]
        if top.0 != self.cl.chain.top() || r.extent() as usize > self.cl.chain.len() || i >= r.extent() {
            limit("AUDIT: a variable outside the context")
        }
        #[cfg(audit)]
        for i in [0, i] {
            // the types beside the chain, which the machine code reads, are those of the cells
            if self.cl.chain.dom(i) != self.cl.cells[self.cl.chain.var(i) as usize].dom {
                limit("AUDIT: the type beside the chain is not the type of the cell")
            }
        }
        // no test: i < range, and range <= depth for every node below an accepted root: no binder is made over a body
        // with a full range (heap.rs), so ranges are exact there, the root's is 0, and each binder on the way down
        // takes one off and has pushed its cell. The word in front of the first cell is NO_CELL, no stamp, all the same
        #[cfg(audit)]
        for i in [0, i, r.extent() - 1] {
            if unsafe { *top.0.add(i as usize) } != self.cl.chain.var(i) {
                limit("AUDIT: the chain and the chain the other way round differ")
            }
        }
        unsafe { *top.0.add(i as usize) }
    }
    /// Where the chain ends now. It ends there again after every call that returns with yes.
    #[inline(always)]
    fn top(&self) -> Top {
        Top(self.cl.chain.top())
    }
    /// True: n is new here, and is stamped now. n is no CONST: their places in `STAMPS` belong to `pair`, and
    /// `const_sub` reads them as its.
    #[inline(always)]
    fn fresh(&self, n: u32, r: &Rec, top: Top) -> bool {
        debug_assert!(r.tag != CONST);
        let k = self.key(r, top);
        self.unstamped(n, r, k) && self.unlike(n, r, k)
    }
    #[inline(always)]
    fn unstamped(&self, n: u32, r: &Rec, k: u32) -> bool {
        let s = unsafe { &mut *stamp(n) };
        if *s == k {
            #[cfg(audit)]
            self.audit_stamp(n, r);
            return false;
        }
        let old = std::mem::replace(s, k);
        #[cfg(audit)]
        {
            walk_both::stamped(n, old);
            walk_yes::stamped(n, old)
        }
        if old == 0 || r.range == 0 {
            return true;
        }
        let same = self.moved(r, old, k);
        #[cfg(audit)]
        self.audit_moved(n, old, k, same);
        !same && (r.flags & F_WIDE == 0 || self.far_new(n))
    }
    /// n has a variable of 64 or more and another stamp. False: it was walked where each of its variables is the one it
    /// is here.
    #[cold]
    #[inline(never)]
    fn far_new(&self, n: u32) -> bool {
        #[cfg(audit)]
        walk_both::trace(&[6, n as u64]);
        let left = unsafe { &mut *std::ptr::addr_of_mut!(FAR_LEFT) };
        *left -= 1;
        if *left >= 0 || !is_file(n) {
            return true;
        }
        if *left == -1 {
            kept().walked.clear()
        }
        *left = -2;
        let new = kept().walked.insert(self.exact_key(n));
        #[cfg(audit)]
        if !new {
            self.audit_far(n)
        }
        new
    }
    /// The node and the cell at its lowest loose variable, whatever its flags say; a closed one has none.
    fn exact_key(&self, n: u32) -> u64 {
        let i = self.low(n, 0);
        two(n, if i == NONE32 { CLOSED } else { self.cl.chain.var(i) })
    }
    /// The lowest loose variable of n from d on, NONE32: it has none.
    #[inline]
    fn low(&self, n: u32, d: u32) -> u32 {
        #[cfg(not(audit))]
        return self.low_from(n, d);
        #[cfg(audit)]
        {
            let (i, all) = (self.low_from(n, d), self.low_all(n, d));
            if i != all {
                limit(&format!("AUDIT: the lowest variable of {n} from {d} on is {all}, by the mask {i}"))
            }
            i
        }
    }
    /// `low` by the mask, as far as that says it.
    ///
    /// What a mask with F_WIDE says too much (heap.rs, `facts`; 63 is `MASK_BITS` - 1). (a) Every loose variable v has the bit min(v, 63). (b) A
    /// bit p that is no loose variable is there because of a loose variable t > p, and all bits from p to min(t, 63)
    /// are set. By induction: a variable of 64 or more sets bit 63, that is (b) with p = 63; an application joins; under
    /// a binder p + 1 becomes p and t becomes t - 1, the bits between move with them, and where t - 1 is still 63 or
    /// more the range of the body is above 64, so bit 63 is set again.
    /// So a lowest bit below 63 whose neighbour above is clear is a variable, and none is lower.
    #[inline]
    fn low_from(&self, n: u32, d: u32) -> u32 {
        let r = nd(n);
        if r.bound_by(d) {
            return NONE32;
        }
        if d < MASK_BITS {
            let m = r.mask & u64::MAX << d;
            let l = m & m.wrapping_neg();
            // without F_WIDE the mask is exact; the last bit has no neighbour above, so it is no variable here
            const ALL: u64 = u64::MAX >> (64 - MASK_BITS);
            if r.flags & F_WIDE == 0 || l << 1 & !m & ALL != 0 {
                return if m == 0 { NONE32 } else { l.trailing_zeros() };
            }
            let least = l.trailing_zeros();
            if least < MASK_BITS - 1 && Self::in_spine(n, least) {
                return least;
            }
            return self.low_search(n, d, least);
        }
        self.low_search(n, d, d)
    }
    /// Is i a loose variable of an argument of the spine n, or of what is at its head, by their masks alone (`low_from`:
    /// a bit whose neighbour above is clear, or any bit of an exact mask)? No: nobody knows. i + 1 has a bit.
    /// `low_search` asks again for each shorter spine, so only the last arguments are looked at.
    #[inline(always)]
    fn in_spine(mut n: u32, i: u32) -> bool {
        let has = |x: u32| {
            let r = nd(x);
            r.mask >> i & 1 != 0 && (r.flags & F_WIDE == 0 || r.mask >> i & 2 == 0)
        };
        for _ in 0..32 {
            if nd(n).tag != APP {
                break;
            }
            if has(nd(n).b) {
                return true;
            }
            n = nd(n).a
        }
        has(n) || matches!(nd(n).tag, LAM | PI) && has(nd(n).a)
    }
    /// `low_from` where the mask does not say it: none is lower than `least`, so whoever finds that one is done.
    #[inline(never)]
    fn low_search(&self, n: u32, d: u32, least: u32) -> u32 {
        let r = nd(n);
        if r.tag == BVAR {
            return if r.a >= d { r.a } else { NONE32 };
        }
        if crate::engine::sp_now() < unsafe { SP_MIN } {
            limit("too deep")
        }
        if let Some(&i) = kept().low.get(&two(n, d)) {
            return i;
        }
        let part = |x: u32| self.low_from(x, d);
        // under one more binder; variable 0 there is asked for by nobody
        let under = |x: u32| match self.low_from(x, d + 1) {
            NONE32 => NONE32,
            i => i - 1,
        };
        let or = |i: u32, next: &dyn Fn() -> u32| if i == least { i } else { i.min(next()) };
        let i = match r.tag {
            APP => or(part(r.a), &|| part(r.b)),
            LAM | PI => or(part(r.a), &|| under(r.b)),
            LET => or(or(part(r.a), &|| part(r.b)), &|| under(r.c)),
            PROJ => part(r.c),
            _ => limit("a node with variables of a kind that has none"),
        };
        // true for the whole file, so it may stay from root to root; only its size is bounded
        if kept().low.len() >= 1 << 20 {
            kept().low.clear()
        }
        kept().low.insert(two(n, d), i);
        i
    }
    /// `low` without what a wide mask says: the plain version, for the audit build.
    #[cfg(audit)]
    fn low_all(&self, n: u32, d: u32) -> u32 {
        let r = nd(n);
        if r.bound_by(d) {
            return NONE32;
        }
        if r.flags & F_WIDE == 0 {
            // the mask is exact, and d < range <= 64
            let m = r.mask >> d;
            return if m == 0 { NONE32 } else { d + m.trailing_zeros() };
        }
        if r.tag == BVAR {
            return if r.a >= d { r.a } else { NONE32 };
        }
        if crate::engine::sp_now() < unsafe { SP_MIN } {
            limit("too deep")
        }
        if let Some(&i) = kept().low_all.get(&two(n, d)) {
            return i;
        }
        // under one more binder; variable 0 there is asked for by nobody
        let under = |x: u32| match self.low_all(x, d + 1) {
            NONE32 => NONE32,
            i => i - 1,
        };
        let i = match r.tag {
            APP => self.low_all(r.a, d).min(self.low_all(r.b, d)),
            LAM | PI => self.low_all(r.a, d).min(under(r.b)),
            LET => self.low_all(r.a, d).min(self.low_all(r.b, d)).min(under(r.c)),
            PROJ => self.low_all(r.c, d),
            _ => limit("a node with variables of a kind that has none"),
        };
        // true for the whole file, so it may stay from root to root; only its size is bounded
        if kept().low_all.len() >= 1 << 20 {
            kept().low_all.clear()
        }
        kept().low_all.insert(two(n, d), i);
        i
    }
    /// n was found well typed under the stamp `old`, another cell at its lowest loose variable. True: so it is under
    /// the cell `new`. Both contexts are gone down side by side, and each variable that matters, one of n or one that
    /// the type or value of such a variable names, has the same type and value there and here, as nodes. So the
    /// variables there go to the variables here at the same distance, and that map respects types: a well typed term
    /// stays well typed.
    #[inline(never)]
    pub(crate) fn moved(&self, r: &Rec, old: u32, new: u32) -> bool {
        moved_trace(old, new);
        if r.flags & F_WIDE != 0 {
            return false;
        }
        self.moved_at(r, old, new)
    }
    /// `moved` for a node without F_WIDE: the two chains of cells side by side. `moved_c` is this function itself.
    #[inline(always)]
    pub(crate) fn moved_at(&self, r: &Rec, old: u32, new: u32) -> bool {
        tick(0);
        let cells = &self.cl.cells;
        let base = cells.as_ptr() as *const u8;
        // the variables that matter; bit 0 is the pair of cells at hand
        let mut m = r.mask >> r.mask.trailing_zeros();
        // cells by their byte offset: 16 bytes each
        let (mut x, mut y) = ((old as usize) << 4, (new as usize) << 4);
        // Long dependent let chains can otherwise make every moved stamp
        // scan the entire context. A miss just rechecks the node.
        let mut budget = 32;
        loop {
            if budget == 0 {
                return false;
            }
            budget -= 1;
            if m & 1 == 0 {
                // between two variables that matter nothing is compared but the cells
                let mut k = m.trailing_zeros();
                m >>= k;
                loop {
                    let (a, b) = (cell_at(base, cells, x), cell_at(base, cells, y));
                    x = (a.next as usize) << 4;
                    y = (b.next as usize) << 4;
                    // the same cells from here on: yes
                    if x == y {
                        tick(1);
                        return true;
                    }
                    if x == 0 || y == 0 {
                        return false;
                    }
                    k -= 1;
                    if k == 0 {
                        break;
                    }
                }
            }
            let (a, b) = (cell_at(base, cells, x), cell_at(base, cells, y));
            // dom and val as one word
            let w = unsafe { (a as *const Cell as *const u64).read_unaligned() };
            if w != unsafe { (b as *const Cell as *const u64).read_unaligned() } {
                return false;
            }
            let (dom, val) = (w as u32, (w >> 32) as u32);
            let d = nd(dom);
            let (mut flags, mut mask) = (d.flags, d.mask);
            // val is 0 nearly always, and node 0's record is all zeros: a branch on it saves the load of its record
            if val != 0 {
                let v = nd(val);
                flags |= v.flags;
                mask |= v.mask;
            }
            if flags & F_WIDE != 0 {
                return false;
            }
            m = m >> 1 | mask;
            x = (a.next as usize) << 4;
            y = (b.next as usize) << 4;
            // the same cells from here on, or nothing left to compare
            if x == y || m == 0 {
                tick(1);
                return true;
            }
            if x == 0 || y == 0 {
                return false;
            }
        }
    }
    /// Check n in the present context unless that was done.
    #[inline(always)]
    fn see(&mut self, n: u32) -> W<()> {
        self.see_at(n, self.top())
    }
    #[inline(always)]
    fn see_at(&mut self, n: u32, top: Top) -> W<()> {
        let r = nd(n);
        if r.tag <= SORT || r.flags & F_CLEAN != 0 && !asks!(self) {
            return Ok(());
        }
        if r.tag == CONST {
            if r.c != 0 {
                return Ok(());
            }
            return self.const_sub(n).map(|_| ());
        }
        if !self.fresh(n, r, top) {
            return Ok(());
        }
        #[cfg(audit)]
        if r.flags & F_CLEAN != 0 {
            // the judge of `pair_block`: what it calls clean is walked all the same
            return match self.enter(n, r) {
                Err(e) => match *e {
                    Stop::Reject(m) => limit(&format!("AUDIT: node {n} is marked clean, but: {m}")),
                    e => Err(e.into()),
                },
                x => x,
            };
        }
        if r.tag == APP {
            self.app(n)
        } else {
            self.enter(n, r)
        }
    }
    #[inline(never)]
    fn enter(&mut self, n: u32, r: &Rec) -> W<()> {
        // no caller of `enter` in the normal build passes an application: `see_at` takes those itself, and the
        // machine code's `enter_c` is reached only for tags above APP
        #[cfg(audit)]
        if r.tag == APP {
            return self.app(n);
        }
        #[cfg(audit)]
        walk_both::trace(&[1, n as u64]);
        self.stack()?;
        tick(2);
        if r.tag == LAM || r.tag == PI {
            // a nesting of domains takes the 128 bytes that it took before `binders` kept its state in registers
            room!(2);
            return self.binders(n, r);
        }
        // the last call, with the frame gone (`room!` in front of it would keep the frame): a nesting of projections
        // takes the 128 bytes of `enter_slow` alone
        self.enter_slow(n, r)
    }
    /// The nodes of `enter` that are rare: `let`, projection, literals, and a loose variable.
    #[inline(never)]
    fn enter_slow(&mut self, n: u32, r: &Rec) -> W<()> {
        match r.tag {
            LET => {
                self.binding(r)?;
                self.see(r.c)?;
                self.cl.pop();
                Ok(())
            }
            PROJ => {
                self.see(r.c)?;
                let m = self.mark();
                self.proj(n)?;
                self.release(m);
                Ok(())
            }
            NAT => match self.pre.nat_ok {
                true => Ok(()),
                false if self.pre.unknown => Err(Stop::Decline("cannot judge the Nat prelude shape".into()).into()),
                false => no("Nat literal without a genuine Nat"),
            },
            STR => match self.pre.string_ok {
                true => Ok(()),
                false if self.pre.unknown => Err(Stop::Decline("cannot judge the String prelude shape".into()).into()),
                false => no("String literal without a genuine String"),
            },
            BYTES => match self.pre.bytes_ok {
                true => Ok(()),
                false if self.pre.unknown => {
                    Err(Stop::Decline("cannot judge the ByteArray prelude shape".into()).into())
                }
                false => no("ByteArray literal without a genuine ByteArray"),
            },
            _ => no("loose bound variable"),
        }
    }
    /// The type of variable i of the context, which has d variables, as it stands beside the chain. i is below d: it is a
    /// variable of a node below an accepted root (`key`).
    #[inline(always)]
    fn dom_of(&self, d: usize, i: u32) -> u32 {
        #[cfg(audit)]
        if d != self.cl.chain.len() || self.cl.chain.dom(i) != self.cl.cells[self.cl.chain[d - 1 - i as usize] as usize].dom {
            limit("AUDIT: the types beside the chain are not those of its cells")
        }
        unsafe { *(DOMS_AT as *const u32).add(DEPTH - d + i as usize) }
    }
    /// A run of lambdas or of function types: the loop keeps its state in locals (the depth, the place of the
    /// innermost cell, the last cell) and pushes by hand. The length of the chain is written once a
    /// binder, before the first call that reads it. The domain is decided by its tag first: a sort, a variable, a
    /// constant with a type known, a clean node need no visit; a variable's type is read off `DOMS`; the rest is out
    /// of line.
    #[inline(always)]
    fn binders(&mut self, n: u32, mut r: &Rec) -> W<()> {
        let _ = n;
        let d0 = self.cl.chain.len();
        let tag = r.tag;
        let mut d = d0;
        let mut top = self.cl.chain.top() as *mut u32;
        let mut last: usize = if d0 == 0 { 0 } else { self.cl.chain[d0 - 1] as usize };
        let mut b_id = r.b;
        loop {
            let a = r.a;
            b_id = r.b;
            let ra = nd(a);
            let ta = ra.tag;
            if ta == APP {
                // an application: no visit when clean, else `fresh` then `app`; a type when its `c` is a sort
                if ra.flags & F_CLEAN == 0 || asks!(self) {
                    if self.fresh(a, ra, Top(top)) {
                        #[cfg(audit)]
                        let clean = ra.flags & F_CLEAN != 0;
                        #[cfg(not(audit))]
                        let clean = false;
                        if clean {
                            #[cfg(audit)]
                            self.see_clean(a, ra)?;
                        } else {
                            self.app(a)?
                        }
                    }
                }
                let t = ra.c;
                if nd(t).tag != SORT {
                    self.is_type_slow(a)?;
                }
            } else if ta == SORT || ta == PI {
                // a sort needs no visit and is a type; a product is walked (and is a type)
                if ta == PI && (ra.flags & F_CLEAN == 0 || asks!(self)) {
                    if self.fresh(a, ra, Top(top)) {
                        #[cfg(audit)]
                        let clean = ra.flags & F_CLEAN != 0;
                        #[cfg(not(audit))]
                        let clean = false;
                        if clean {
                            #[cfg(audit)]
                            self.see_clean(a, ra)?;
                        } else {
                            self.enter(a, ra)?
                        }
                    }
                }
            } else if ta == BVAR {
                // a variable: no visit; a type when its domain in `DOMS` is a sort (one load, not chain, cell, dom)
                // a variable of a node below an accepted root is below the depth (`key`): the index is inside
                let t = self.dom_of(d, ra.a);
                if nd(t).tag != SORT {
                    self.is_type_slow(a)?;
                }
            } else if ta == CONST {
                if ra.c == 0 && (ra.flags & F_CLEAN == 0 || asks!(self)) {
                    self.const_sub(a)?;
                }
                let t = ra.c;
                if nd(t).tag != SORT {
                    self.is_type_slow(a)?;
                }
            } else {
                // a lambda, a `let`, a projection, a literal: a clean node needs no visit; else `fresh` then `enter`
                if ra.flags & F_CLEAN == 0 || asks!(self) {
                    if self.fresh(a, ra, Top(top)) {
                        #[cfg(audit)]
                        let clean = ra.flags & F_CLEAN != 0;
                        #[cfg(not(audit))]
                        let clean = false;
                        if clean {
                            #[cfg(audit)]
                            self.see_clean(a, ra)?;
                        } else {
                            self.enter(a, ra)?
                        }
                    }
                }
                self.is_type_slow(a)?;
            }
            // as `push`: the audit build walks made-up terms, too, whose nodes are the engine's
            #[cfg(all(any(tiny, narrow, alike_judge), not(audit)))]
            if !is_file(a) {
                limit("AUDIT: a cell whose type or value is no node of the file")
            }
            // push(a, 0) by hand: `KIDS` of the last cell, (dom, val) as one 8-byte word with (dom, 0), chain,
            // `DOMS` and slot; only the miss calls `intern`
            // cell 0 is all zeros and a node of the file has an id from NU up (the engine's from E0), so a miss
            // (`id == 0`) fails the compare as it stands: no test of `id` is needed
            let id = unsafe { *(KIDS_AT as *const u32).add(last) };
            let id = if unsafe { *(CELLS_AT as *const u64).add((id as usize) << 1) } == a as u64 {
                id
            } else {
                self.cl.intern_c(a, last as u32)
            };
            d += 1;
            if d >= DEPTH {
                limit("too many open binders");
            }
            unsafe {
                *(CHAIN_AT as *mut u32).add(d - 1) = id;
                // the chain the other way round, and `DOMS` beside it (a constant offset from `DOWN_AT`): the same index
                top = top.wrapping_sub(1);
                *top = id;
                *(top.wrapping_byte_add(DOMS_AT - DOWN_AT) as *mut u32) = a;
                *(SLOTS as *mut [u32; 2]).add(d - 1) = [0, (d - 1) as u32];
            }
            last = id as usize;
            self.cl.chain.set_len(d);
            let b = nd(b_id);
            if b.tag != tag {
                break;
            }
            if b.flags & F_CLEAN != 0 && !asks!(self) || !self.fresh(b_id, b, Top(top)) {
                self.cl.chain.set_len(d0);
                return Ok(());
            }
            r = b;
        }
        // the body of the last binder: its tag and record are at hand (`b`), so the visit and the question are
        // decided without looking it up again
        let b = nd(b_id);
        let bt = b.tag;
        if bt > SORT && !(bt == CONST && b.c != 0) && !(b.flags & F_CLEAN != 0 && !asks!(self)) {
            if bt == CONST {
                self.const_sub(b_id)?;
            } else if self.fresh(b_id, b, Top(top)) {
                #[cfg(audit)]
                let clean = b.flags & F_CLEAN != 0;
                #[cfg(not(audit))]
                let clean = false;
                if clean {
                    #[cfg(audit)]
                    self.see_clean(b_id, b)?;
                } else if bt == APP {
                    self.app(b_id)?
                } else {
                    self.enter(b_id, b)?
                }
            }
        }
        if tag == PI {
            let ok = if bt == APP || bt == CONST {
                nd(b.c).tag == SORT
            } else if bt == SORT || bt == PI {
                true
            } else if bt == BVAR {
                // a variable of a node below an accepted root is below the depth (`key`): the index is inside
                let t = self.dom_of(d, b.a);
                nd(t).tag == SORT
            } else {
                false
            };
            if !ok {
                self.is_type_slow(b_id)?;
            }
        }
        self.cl.chain.set_len(d0);
        Ok(())
    }
    /// The audit build walks a node marked clean all the same: the judge of `pair_block`.
    #[cfg(audit)]
    #[inline(always)]
    fn see_clean(&mut self, n: u32, r: &Rec) -> W<()> {
        match self.enter(n, r) {
            Err(e) => match *e {
                Stop::Reject(m) => limit(&format!("AUDIT: node {n} is marked clean, but: {m}")),
                e => Err(e.into()),
            },
            x => x,
        }
    }
    /// The type and the value of a `let`; its variable is open afterwards.
    fn binding(&mut self, r: &Rec) -> W<()> {
        self.see(r.a)?;
        self.is_type(r.a)?;
        self.has_type(r.b, cl(r.a, self.cl.here()))?;
        self.cl.push(r.a, r.b);
        Ok(())
    }
    /// An application, stamped. Its functions that are new here too are done with it. On the way down everything is
    /// settled that needs no type at hand: arguments whose check was settled when they were read (`F_ARG`) or is by a
    /// program (`pair_var`). A function whose own check is settled needs no stamp: what is left of it is its argument
    /// and its function, which have stamps.
    #[cfg(not(any(audit, plainapp)))]
    #[inline(always)]
    fn app(&mut self, n: u32) -> W<()> {
        match unsafe { walk_app::lke_app(self, n, self.cl.chain.top()) } {
            None => Ok(()),
            Some(e) => Err(e),
        }
    }
    /// The same in plain code: what `walk_app.rs` must do, and what the audit build runs.
    #[cfg(any(audit, plainapp))]
    #[inline(never)]
    fn app(&mut self, n: u32) -> W<()> {
        #[cfg(audit)]
        if walk_both::by_hand() {
            return unsafe { walk_app::lke_app(self, n, self.cl.chain.top()) }.map_or(Ok(()), Err);
        }
        self.stack()?;
        tick(2);
        #[cfg(not(audit))]
        let (mut open, run) = ([0u32; RUN], RUN);
        #[cfg(audit)]
        let (mut open, run) = (vec![0u32; RUN], walk_both::run());
        let (mut k, mut m) = (0, n);
        let top = self.top();
        loop {
            let r = nd(m);
            tick(3);
            if r.flags & F_ARG != 0 {
                self.see_at(r.b, top)?;
            } else if {
                let x = nd(r.b);
                #[cfg(audit)]
                let x = self.audit_var(r, x);
                x.tag != BVAR || !self.pair_var(r, x.a)
            } {
                #[cfg(audit)]
                if k == open.len() {
                    open.push(0)
                }
                open[if cfg!(audit) { k } else { k & (RUN - 1) }] = m;
                k += 1;
            }
            let f = r.a;
            let q = nd(f);
            if q.tag != APP {
                if q.tag != CONST || q.c == 0 {
                    self.see_at(f, top)?
                }
                break;
            }
            if q.flags & F_CLEAN != 0 && !asks!(self) || q.flags & F_ARG == 0 && !self.fresh(f, q, top) {
                break;
            }
            if k == run {
                self.app(f)?;
                break;
            }
            m = f;
        }
        if k != 0 {
            self.arguments(&open[..k])
        } else {
            Ok(())
        }
    }
    /// The arguments of one spine that are not settled, outermost first: `list` has the applications.
    #[cfg(any(audit, plainapp))]
    #[inline(never)]
    fn arguments(&mut self, list: &[u32]) -> W<()> {
        let mark = self.mark();
        let mut s = Spine { args: 0, done: 0, run: cl(0, 0), fun: cl(0, 0) };
        for &m in list.iter().rev() {
            self.argument_at(list[0], m, &mut s)?
        }
        self.release(mark);
        Ok(())
    }
    /// One of them: the argument of m; `last` is the outermost of these applications. It is walked unless it is a lambda,
    /// which is walked with the type it must have at hand, and has the type the function wants. The front: the argument
    /// is visited and `pair_more` asked; what is rare lies behind it, in functions of its own.
    #[inline(always)]
    fn argument_at(&mut self, last: u32, m: u32, s: &mut Spine) -> W<()> {
        let r = nd(m);
        let a = nd(r.b);
        let under = a.tag == LAM || a.tag == LET;
        if !under {
            self.see(r.b)?
        }
        // one of the two types is not read off a constant: it may be a node of the context. `done` stays behind: what
        // `s` knows is not used for the next one
        if a.tag == APP && (r.c == 0 || a.c == 0) || (a.tag == CONST || a.tag == BVAR) && r.c == 0 {
            if self.pair_more(r, a) {
                // a lambda at the head goes on being read as one; the type of the whole function is not wanted for the
                // next argument
                let g = if nd(r.a).tag == LAM {
                    cl(r.a, self.cl.here())
                } else if s.done == r.a {
                    s.fun
                } else {
                    cl(0, 0)
                };
                if m != last && g.n != 0 && nd(g.n).tag == LAM {
                    self.argument_lam(g, r.b, m, s);
                }
                return Ok(());
            }
        }
        let f = nd(r.a);
        let td = if f.tag == APP || f.tag == CONST { f.c } else { 0 };
        if td != 0 && nd(td).tag == PI {
            self.argument_domain(last, m, s, under, td)
        } else {
            self.argument(r, under, m != last, s)?;
            s.done = m;
            Ok(())
        }
    }
    /// The lambda at the head of the spine, after `pair_more` said yes: the next argument is read with its body.
    #[inline(never)]
    fn argument_lam(&mut self, g: Cl, a: u32, m: u32, s: &mut Spine) {
        s.fun = self.apply(g, a);
        s.run = cl(0, 0);
        s.done = m;
    }
    /// The common case: the domain is read off the type of the constant at the head. One environment serves all of
    /// them: the arguments of the outermost function lie in it, and how many there are is written anew for each.
    /// Nobody keeps the number of an environment longer than the check it was made for: numbers are given out again
    /// after `release`.
    #[inline(always)]
    fn argument_domain(&mut self, last: u32, m: u32, s: &mut Spine, under: bool, td: u32) -> W<()> {
        let r = nd(m);
        let d = nd(td).a;
        let t = if bare(d) {
            cl(d, 0)
        } else {
            if s.args == 0 {
                s.args = self.spine_env(nd(last).a)?
            }
            unsafe { (*env_at(s.args)).len = nargs(r.a) as u32 }
            cl(d, s.args)
        };
        // what `s` knows of the function is not read again: `done` is no function of what follows
        if under {
            self.has_type_under(r.b, t)
        } else {
            let mark = self.mark();
            self.fits(r.b, t)?;
            self.release(mark);
            Ok(())
        }
    }
    /// The argument of the application r where the head's type does not show what the function wants. `more`: another
    /// argument follows. A lambda, which is walked, says itself what it takes: its own type, for which all below it
    /// would be built and typed, is not wanted.
    #[inline(never)]
    fn argument(&mut self, r: &Rec, under: bool, more: bool, s: &mut Spine) -> W<()> {
        // the function as far as it is known, valid only for the argument right behind `done`
        let g = if nd(r.a).tag == LAM {
            cl(r.a, self.cl.here())
        } else if s.done == r.a {
            s.fun
        } else {
            cl(0, 0)
        };
        s.fun = cl(0, 0);
        let lam = g.n != 0 && nd(g.n).tag == LAM;
        let p = if lam {
            g
        } else {
            let t = if s.done == r.a && s.run.n != 0 {
                s.run
            } else if g.n != 0 {
                self.type_clo(g)?
            } else {
                self.type_of(r.a)?
            };
            let Some(p) = self.to_pi(t)? else { return no("applied term is not a function") };
            p
        };
        s.run = cl(0, 0);
        let d = nd(p.n).a;
        let t = cl(d, if bare(d) { 0 } else { p.e });
        #[cfg(audit)]
        if lam && nd(r.a).work < 64 && asks!(self) {
            // the old way: the type of the whole function, then its domain
            let mark = self.mark();
            let u = self.type_of(r.a)?;
            let Some(q) = self.to_pi(u)? else { limit("AUDIT: a lambda whose type is no function type") };
            self.audit_eq("the domain in a lambda", t, cl(nd(q.n).a, q.e));
            self.release(mark);
        }
        if under {
            self.has_type_under(r.b, t)?
        } else {
            let mark = self.mark();
            self.fits(r.b, t)?;
            self.release(mark);
        }
        // a lambda and a function type are read on alike: the body with the argument for its variable
        if more {
            let b = self.apply(p, r.b);
            if lam {
                s.fun = b
            } else {
                s.run = b
            }
        }
        Ok(())
    }
    /// What the function type p leaves when it is given the argument a of the present context.
    #[inline]
    fn apply(&mut self, p: Cl, a: u32) -> Cl {
        let b = nd(p.n).b;
        if bare(b) {
            return cl(b, 0);
        }
        let v = self.arg(a);
        cl(b, self.extend(p.e, v))
    }

    /// n has type t, a type that is checked. n is walked where it is new.
    #[inline]
    pub(crate) fn has_type(&mut self, n: u32, t: Cl) -> W<()> {
        if nd(n).tag == LAM || nd(n).tag == LET {
            return self.has_type_under(n, t);
        }
        let mark = self.mark();
        self.see(n)?;
        self.fits(n, t)?;
        self.release(mark);
        Ok(())
    }
    #[cfg(not(any(audit, plainapp)))]
    #[inline(always)]
    fn has_type_under(&mut self, n: u32, t: Cl) -> W<()> {
        match unsafe { walk_app::lke_under(self, n, self.cl.chain.top(), two(t.n, t.e)) } {
            None => Ok(()),
            Some(e) => Err(e),
        }
    }
    /// n, a lambda or a `let`, has the type t. The same in plain code.
    #[cfg(any(audit, plainapp))]
    fn has_type_under(&mut self, mut n: u32, mut t: Cl) -> W<()> {
        #[cfg(audit)]
        if walk_both::by_hand() {
            return unsafe { walk_app::lke_under(self, n, self.cl.chain.top(), two(t.n, t.e)) }.map_or(Ok(()), Err);
        }
        let d0 = self.cl.chain.len();
        let mark = self.mark();
        loop {
            let r = nd(n);
            let d = self.cl.chain.len();
            if r.tag == LAM {
                self.stack()?;
                let Some(p) = self.to_pi(t)? else { return no("a lambda where no function is wanted") };
                let q = nd(p.n);
                if self.fresh(n, r, self.top()) {
                    self.see(r.a)?;
                    self.is_type(r.a)?;
                }
                self.equal(cl(r.a, self.cl.here()), cl(q.a, p.e))?;
                self.cl.push(r.a, 0);
                t = cl(q.b, self.under_own(p.e, d, p.e >= mark.1));
                n = r.b;
            } else if r.tag == LET {
                self.stack()?;
                self.under_let(n, r)?;
                n = r.c;
            } else {
                break;
            }
        }
        self.see(n)?;
        self.fits(n, t)?;
        self.cl.chain.truncate(d0);
        self.release(mark);
        Ok(())
    }
    /// n, a `let`, whose type is at hand: its variable is open afterwards.
    #[inline(always)]
    fn under_let(&mut self, n: u32, r: &Rec) -> W<()> {
        // walked in this context: so its value has its type
        if self.fresh(n, r, self.top()) {
            self.binding(r)
        } else {
            self.cl.push(r.a, r.b);
            Ok(())
        }
    }
    /// n, walked and no lambda or `let`, has the type t.
    // out of line, as the compiler had it: it stands in the frames of its callers otherwise, bytes of stack a turn
    #[inline(never)]
    fn fits(&mut self, n: u32, t: Cl) -> W<()> {
        let r = nd(n);
        // a type: its sort is compared at once
        if r.tag == SORT || r.tag == PI {
            let ok = match self.to_sort(t)? {
                Some(want) => {
                    let l = self.level_of(n)?;
                    self.lv.eq(l, want)
                }
                None => false,
            };
            #[cfg(audit)]
            if ok {
                self.audit_typed("the sort of a type", n, t)
            }
            if ok {
                Ok(())
            } else {
                no(MISMATCH)
            }
        } else {
            let have = match r.tag {
                // the two common ones without a call
                APP if r.c != 0 => cl(r.c, if bare(r.c) { 0 } else { self.spine_env(n)? }),
                BVAR => self.type_of_var(r),
                _ => self.type_of(n)?,
            };
            #[cfg(audit)]
            self.audit_typed("the type of a term", n, have);
            self.equal(have, t)
        }
    }

    // ---------------------------------------------------------------------------------------- types
    /// n, walked in the present context, is a type.
    #[inline(always)]
    fn is_type(&mut self, n: u32) -> W<()> {
        let r = nd(n);
        let t = match r.tag {
            SORT | PI => return Ok(()),
            APP | CONST => r.c,
            BVAR => self.dom_of(self.cl.chain.len(), r.a),
            _ => 0,
        };
        // node 0 is all zeros: its tag is NIL, not SORT, so `t == 0` falls through to the slow way as it stands
        if nd(t).tag == SORT {
            return Ok(());
        }
        self.is_type_slow(n)
    }
    #[inline(never)]
    fn is_type_slow(&mut self, n: u32) -> W<()> {
        #[cfg(audit)]
        walk_both::trace(&[4, n as u64]);
        let m = self.mark();
        let t = self.type_of(n)?;
        if self.to_sort(t)?.is_none() {
            return no("the type is not a sort");
        }
        self.release(m);
        Ok(())
    }
    /// n, walked in the present context, is a type: the l with n : Sort l.
    pub(crate) fn level_of(&mut self, n: u32) -> W<LevelId> {
        let r = nd(n);
        match r.tag {
            SORT => Ok(self.lv.mk(LNode::Succ(r.a))),
            PI => {
                unsafe {
                    LEVELS_LEFT -= 1;
                    if LEVELS_LEFT < 0 {
                        return self.level_kept(n);
                    }
                }
                self.level_of_pi(n, r)
            }
            APP | CONST if r.c != 0 && nd(r.c).tag == SORT => {
                let s = self.const_sub(r.head)?;
                Ok(self.lv.sub_level(nd(r.c).a, s))
            }
            _ => {
                let m = self.mark();
                let t = self.type_of(n)?;
                let Some(l) = self.to_sort(t)? else { return no("the type is not a sort") };
                self.release(m);
                Ok(l)
            }
        }
    }
    /// The product n when the root's steps are used up: its level is kept.
    #[cold]
    #[inline(never)]
    fn level_kept(&mut self, n: u32) -> W<LevelId> {
        let left = unsafe { &mut *std::ptr::addr_of_mut!(LEVELS_LEFT) };
        if *left == -1 {
            kept().levels.clear()
        }
        *left = -2;
        if !is_file(n) {
            return self.level_of_pi(n, nd(n));
        }
        let key = self.exact_key(n);
        if let Some(&l) = kept().levels.get(&key) {
            #[cfg(audit)]
            self.audit_level(n, l)?;
            return Ok(l);
        }
        let l = self.level_of_pi(n, nd(n))?;
        kept().levels.insert(key, l);
        Ok(l)
    }
    #[inline(always)]
    fn level_of_pi(&mut self, n: u32, r: &Rec) -> W<LevelId> {
        self.stack()?;
        self.cl.push(r.a, 0);
        let b = self.level_of(r.b)?;
        self.cl.pop();
        // a proposition, whatever the level of the domain is; that the domain is a type was asked when n was walked
        // (`binders`, `has_type_under`): who asks for the level of n has walked it
        if b == 0 {
            #[cfg(audit)]
            if asks!(self) {
                if let Err(e) = self.level_of(r.a) {
                    if let Stop::Reject(m) = *e {
                        limit(&format!("AUDIT: the domain of the proposition {n}: {m}"))
                    }
                }
            }
            return Ok(0);
        }
        let a = self.level_of(r.a)?;
        Ok(self.lv.mk(LNode::IMax(a, b)))
    }
    /// The type of a variable of the context.
    #[inline(always)]
    fn type_of_var(&self, r: &Rec) -> Cl {
        let p = self.cl.chain.len() - 1 - r.a as usize;
        let t = self.dom_of(self.cl.chain.len(), r.a);
        cl(t, if bare(t) { 0 } else { ctx_env(p) })
    }
    /// The type of n, walked in the present context.
    pub(crate) fn type_of(&mut self, n: u32) -> W<Cl> {
        let r = nd(n);
        match r.tag {
            BVAR => Ok(self.type_of_var(r)),
            APP if r.c != 0 => Ok(cl(r.c, if bare(r.c) { 0 } else { self.spine_env(n)? })),
            // the engine reads a lambda's body with the arguments in its environment
            APP if nd(r.head).tag == LAM => {
                let here = self.cl.here();
                Ok(self.type_clo(cl(n, here))?)
            }
            APP => {
                self.stack()?;
                let t = self.type_of(r.a)?;
                let Some(p) = self.to_pi(t)? else { return no("applied term is not a function") };
                Ok(self.apply(p, r.b))
            }
            CONST => {
                let s = self.const_sub(n)?;
                Ok(cl(inf(r.a).ty, if s == 0 { 0 } else { self.cl.new_env(0, s).0 }))
            }
            SORT | PI => {
                let l = self.level_of(n)?;
                Ok(cl(self.mk_sort(l), 0))
            }
            PROJ => self.proj(n),
            NAT => Ok(cl(self.mk_const(self.pre.nat, 0), 0)),
            STR => Ok(cl(self.mk_const(self.pre.string, 0), 0)),
            BYTES => Ok(cl(self.mk_const(self.pre.byte_array, 0), 0)),
            _ => {
                let here = self.cl.here();
                Ok(self.type_clo(cl(n, here))?)
            }
        }
    }
    /// The type of the projection n, whose structure is walked; everything the rule asks is checked.
    fn proj(&mut self, n: u32) -> W<Cl> {
        let r = nd(n);
        let (s, i, x) = (r.a, r.b, r.c);
        let info = inf(s);
        if info.kind != K_IND {
            return no("projection of a non-inductive type");
        }
        // files older than format 3.2.0 have no such flag: asked below, where the type of x is known
        let old = info.flags & I_PROJ == 0;
        if old && self.format_320 || info.ind == 0 {
            return no("projection of a type without projections");
        }
        let c = inf(info.ind);
        if c.kind != K_CTOR {
            return no("projection of a type without a constructor");
        }
        if i >= c.nf as u32 {
            return no("projection index out of range");
        }
        let np = info.np as usize;
        // `type_of` asks at an application alone, and here a projection of a projection comes back
        crate::tables::deep();
        let mut t = self.type_of(x)?;
        t = self.core(t);
        let direct = |t: Cl| t.n != 0 && nargs(t.n) == np && nd(nd(t.n).head).tag == CONST && nd(nd(t.n).head).a == s;
        if !direct(t) {
            t = self.whnf_clo(t)?;
            if !direct(t) {
                return no("projection of a term whose type is not this structure");
            }
        }
        if old && !self.proj_old(s, i, x, t)? {
            return no("projection of a type without projections");
        }
        let h = nd(nd(t.n).head);
        let levels = self.lv.sub_list(h.b, env(t.e).ls);
        if self.lv.list(levels).len() as u32 != c.nup {
            return no("constant given the wrong number of universe levels");
        }
        let ls = self.lv.sub(c.up, levels);
        // the constructor's type below its parameters and the fields before this one
        let mut b = c.ty;
        for _ in 0..np + i as usize {
            if nd(b).tag != PI {
                return Err(Stop::Decline("a constructor's type that is no manifest function type".into()).into());
            }
            b = nd(b).b;
        }
        if nd(b).tag != PI {
            return Err(Stop::Decline("a constructor's type that is no manifest function type".into()).into());
        }
        let f = nd(b).a;
        let (e, off) = self.cl.new_env(np as u32 + i, ls);
        let mut m = t.n;
        for j in (0..np).rev() {
            *slot(off + j as u32) = [nd(m).b, t.e];
            m = nd(m).a;
        }
        let (mask, here) = (nd(f), self.cl.here());
        for j in 0..i {
            // a slot nobody reads names no variable
            let v = i - 1 - j;
            let used = mask.flags & F_WIDE != 0 || v < crate::heap::MASK_BITS && mask.mask >> v & 1 != 0;
            *slot(off + np as u32 + j) = if used { [self.mk_proj(s, j, x), here] } else { [0, u32::MAX] };
        }
        let f = cl(f, e);
        let Some(ind) = self.env.induct(s) else { return no("projection of a non-inductive type") };
        let (level, prop) = (ind.level, ind.flags.is_impredicative);
        if prop || self.lv.is_zero(level) {
            let l = self.sort_clo(f)?;
            if !self.lv.is_zero(l) {
                return no("projection of a structure in Prop whose field is not a proposition");
            }
        }
        #[cfg(audit)]
        self.audit_typed("the type of a projection", n, f);
        Ok(f)
    }
    /// The plain rule for old files (`proj_allowed`), asked about x : t in the present context.
    #[cold]
    #[inline(never)]
    fn proj_old(&mut self, s: NameId, i: u32, x: u32, t: Cl) -> W<bool> {
        let (x, t) = (self.force(cl(x, self.cl.here()))?, self.force(t)?);
        // new variables of the plain rules are numbered above all that occur
        let d = std::mem::replace(&mut self.depth, (self.cl.chain.len() as u32).max(nd(x).cell.max(nd(t).cell) as u32));
        let r = self.proj_allowed(s, i, x, t);
        self.depth = d;
        Ok(r?)
    }
    /// The function type t is or becomes, a closure at a PI; None: it is none.
    #[inline]
    fn to_pi(&mut self, t: Cl) -> W<Option<Cl>> {
        if nd(t.n).tag == PI {
            return Ok(Some(t));
        }
        self.to_tag(t, PI)
    }
    fn to_tag(&mut self, t: Cl, tag: u8) -> W<Option<Cl>> {
        #[cfg(audit)]
        {
            walk_both::trace(&[5, tag as u64]);
            walk_both::trace_cl(t)
        }
        let t = self.core(t);
        let r = nd(t.n);
        if r.tag == tag {
            return Ok(Some(t));
        }
        if r.tag == SORT || r.tag == PI {
            return Ok(None);
        }
        let t = self.whnf_clo(t)?;
        Ok(if nd(t.n).tag == tag { Some(t) } else { None })
    }
    /// The level of the sort t is or becomes; None: it is none.
    #[inline]
    fn to_sort(&mut self, t: Cl) -> W<Option<LevelId>> {
        let t = if nd(t.n).tag == SORT { Some(t) } else { self.to_tag(t, SORT)? };
        Ok(t.map(|t| self.lv.sub_level(nd(t.n).a, env(t.e).ls)))
    }
    /// The closures x and y of the present context, two types, must be equal. The walk's own comparison first, then the
    /// engine.
    #[inline(always)]
    fn equal(&mut self, mut x: Cl, mut y: Cl) -> W<()> {
        if Self::one(&mut x, &mut y) {
            #[cfg(audit)]
            self.audit_eq("one", x, y);
            // the audit build goes on and asks its wrong questions
            if !asks!(self) {
                return Ok(());
            }
        }
        // every closure of the walk has k = 0; the two words leave it out
        #[cfg(audit)]
        if x.k | y.k != 0 {
            limit("AUDIT: a type with local variables")
        }
        self.equal_slow(two(x.n, x.e), two(y.n, y.e))
    }
    /// True: x and y are the same closure once variables are looked up, or a closed node without level parameters.
    /// Three of five questions.
    #[inline(always)]
    fn one(x: &mut Cl, y: &mut Cl) -> bool {
        while nd(x.n).tag == BVAR {
            let [n, e] = entry(x.e, nd(x.n).a);
            (x.n, x.e) = (n, e)
        }
        while nd(y.n).tag == BVAR {
            let [n, e] = entry(y.e, nd(y.n).a);
            (y.n, y.e) = (n, e)
        }
        x.n == y.n && (x.e == y.e || x.n != 0 && bare(x.n))
    }
    /// The machine code and the plain version give the same key and the same answer.
    #[cfg(any(audit, ask_both))]
    fn ask_both(&mut self, x: u64, y: u64, key: &Key, at: usize) {
        let mut k: Key = Key([const { std::mem::MaybeUninit::zeroed() }; WORDS + STRIDE]);
        let a = unsafe { self.question(x, y, &mut k) };
        let same = if a.is_null() {
            at == 0
        } else {
            let n = k.words()[2] as usize >> 32 & 31;
            (at == YES) == unsafe { alike(&k, a) } && (at == YES || at == a as usize) && k.words()[..n] == key.words()[..n]
        };
        if !same {
            let s = format!(
                "AUDIT: the question by machine code and by the plain version: {x:x} {y:x}: {at:x} {:x?}, plain {a:?} {:x?}",
                key.words(),
                k.words()
            );
            if cfg!(audit) {
                limit(&s)
            }
            eprintln!("{s}");
            std::process::exit(3)
        }
        unsafe {
            ASKS[(at == YES) as usize + 2 * (at == 0) as usize] += 1;
            #[cfg(ask_both)]
            if ASKS[0].is_power_of_two() && at > 1 {
                eprintln!("ASK new {}, yes {}, no key {}", ASKS[0], ASKS[1], ASKS[2])
            }
        }
    }
    #[inline(never)]
    fn equal_slow(&mut self, x: u64, y: u64) -> W<()> {
        #[cfg(audit)]
        {
            walk_both::trace(&[2, self.cl.chain.len() as u64]);
            walk_both::trace_cl(cl(x as u32, (x >> 32) as u32));
            walk_both::trace_cl(cl(y as u32, (y >> 32) as u32))
        }
        // Compare exact slot identities (including each slot's environment)
        // and level substitutions before doing any work on a cache key.
        if !cfg!(flow_attack) && unsafe { Self::same_inputs(x, y) } && !self.ex.watch {
            self.audit_eq("same closure inputs", word_cl(x), word_cl(y));
            if !asks!(self) {
                return Ok(());
            }
        }
        // The key lies at a fixed address (`walk_ask::KEY`): `equal_slow` is not entered again between the question and
        // `keep`. It is called by `equal` and by the visit's machine code alone, and what runs in between (`walk_eq`,
        // `conv` and below) calls of the walk only `type_of`, `level_of` and what these need, none of which compares.
        // `--cfg ask_both` holds that to every question; the audit build's judge does walk in between and puts the key back.
        #[cfg(any(audit, ask_both))]
        let key: &mut Key = unsafe { &mut *std::ptr::addr_of_mut!(walk_ask::KEY) };
        // null: a question without a key
        #[cfg(not(audit))]
        let at = {
            let at = unsafe { lke_ask(self, x, y) };
            #[cfg(ask_both)]
            self.ask_both(x, y, key, at);
            if at == YES {
                return Ok(());
            }
            at as *mut Asked
        };
        #[cfg(audit)]
        let at = {
            // it looks at all words
            key.0.fill(std::mem::MaybeUninit::zeroed());
            if !self.audit_skip() {
                let at = unsafe { lke_ask(self, x, y) };
                self.ask_both(x, y, key, at)
            }
            let at = unsafe { self.question(x, y, key) };
            if !at.is_null() {
                self.audit_question(word_cl(x), word_cl(y), key.words());
                if unsafe { alike(key, at) } {
                    self.audit_eq("asked before", word_cl(x), word_cl(y));
                    if !asks!(self) {
                        return Ok(());
                    }
                }
            }
            at
        };
        #[cfg(any(audit, ask_both))]
        let asked = key.words();
        let (x, y) = (word_cl(x), word_cl(y));
        const _: () = {
            assert!(std::mem::offset_of!(Clos, stop) == 0);
            assert!(std::mem::offset_of!(Clos, etop) == 4);
        };
        // Same cursor pair as mark/release, saved as a single word.
        let m = unsafe { std::ptr::addr_of!(self.cl).cast::<u64>().read_unaligned() };
        tick(4);
        let yes = self.walk_eq(x, y);
        walk_eq::pairs(yes);
        #[cfg(audit)]
        if !walk_yes::inside() {
            self.audit_walk(x, y)
        }
        if yes {
            self.audit_eq("walk", x, y);
            #[cfg(any(audit, ask_both))]
            unsafe { walk_ask::unchanged(&asked) }
            unsafe { keep(at) }
            unsafe { std::ptr::addr_of_mut!(self.cl).cast::<u64>().write_unaligned(m) };
            if self.ex.watch {
                self.look_at(x, y)
            }
            return Ok(());
        }
        unsafe { std::ptr::addr_of_mut!(self.cl).cast::<u64>().write_unaligned(m) };
        #[cfg(walkonly)]
        return if walk_eq::count_only() { Ok(()) } else { no(MISMATCH) };
        #[allow(unreachable_code)]
        let r = self.conv(x, y);
        unsafe { std::ptr::addr_of_mut!(self.cl).cast::<u64>().write_unaligned(m) };
        if !r? {
            return no(MISMATCH);
        }
        #[cfg(any(audit, ask_both))]
        unsafe { walk_ask::unchanged(&asked) }
        unsafe { keep(at) }
        if self.ex.watch {
            self.look_at(x, y)
        }
        Ok(())
    }
}

/// No variable, no node.
const NONE32: u32 = u32::MAX;
/// The trace of `moved` and `moved_c`, in one place: the audit build and `visit_trace.sh` read it here.
#[inline(always)]
fn moved_trace(old: u32, new: u32) {
    #[cfg(audit)]
    walk_both::trace(&[3, two(old, new)]);
}
/// The cell at byte offset `x` of the table: its id comes from `push`, and cells are never dropped, so it is inside
/// the table.
#[inline(always)]
fn cell_at<'a>(base: *const u8, cells: &'a [Cell], x: usize) -> &'a Cell {
    #[cfg(audit)]
    {
        let _ = base;
        &cells[x >> 4]
    }
    #[cfg(not(audit))]
    {
        let _ = cells;
        unsafe { &*(base.add(x) as *const Cell) }
    }
}
#[inline(always)]
fn two(a: u32, b: u32) -> u64 {
    a as u64 | (b as u64) << 32
}
#[inline(always)]
fn word_cl(x: u64) -> Cl {
    cl(x as u32, (x >> 32) as u32)
}
#[cfg(any(audit, ask_both))]
static mut ASKS: [u64; 3] = [0; 3];
/// The test builds: the nodes that the walk and the comparison keep for the whole run; `now`: the present era, in which no
/// question was asked yet (gone.rs).
#[cfg(any(audit, tiny))]
pub fn nodes_that_stay(now: u32, one: &mut dyn FnMut(&'static str, u32)) {
    for key in &w().seen {
        one("the pairs found equal", key[0] as u32);
        one("the pairs found equal", (key[0] >> 32) as u32)
    }
    for s in &w().subs {
        one("the substitutions of constants", s[0])
    }
    let k = kept();
    for &key in k.levels.keys().chain(&k.walked).chain(k.low.keys()) {
        one("what a root keeps", key as u32)
    }
    if asked_in(now) {
        limit("AUDIT: a question of an era that has only begun is remembered")
    }
}
