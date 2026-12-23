//! The walk that checks a term of the file: each node once in each context it can tell apart.
//!
//! No term is opened or rebuilt. The context is the stack of cells in `clo`; a node is entered again only if the cell
//! at its lowest loose variable is not the one it was entered under last (`STAMPS`, conditions 8, 9); closed nodes are
//! entered once in the run. A stamp says "well typed in this context, whatever the level parameters are, given the
//! constants declared so far", never "has the expected type" (condition 5): what a place expects is asked again at
//! every place. A failure ends the run, so a stamp may be written before the node's children are done: their ids are
//! smaller, there is no circle. A node that comes back under another cell is not entered either if the variables that
//! matter to it have the same types and values there and here (`moved`).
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
#[path = "walk_eq.rs"]
mod walk_eq;
#[cfg(audit)]
#[path = "walk_audit.rs"]
mod walk_audit;
#[cfg(audit)]
#[path = "walk_stamps.rs"]
mod walk_stamps;
#[cfg(audit)]
#[path = "walk_yes.rs"]
mod walk_yes;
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
}
static mut KEPT: Option<Kept> = None;
fn kept() -> &'static mut Kept {
    unsafe { (*std::ptr::addr_of_mut!(KEPT)).get_or_insert_with(Kept::default) }
}
/// A new term is walked: its free steps are all there, and nothing is kept (it is emptied when they are used up).
fn kept_anew() {
    unsafe { (LEVELS_LEFT, FAR_LEFT) = (FREE_STEPS, FREE_STEPS) }
}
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
struct Spine {
    args: u32,
    done: u32,
    run: Cl,
    fun: Cl,
}

/// The place of the innermost cell; the cell of variable i lies i places before it.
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
        let l = self.see(n).and_then(|()| self.level_of(n)).map_err(|e| *e)?;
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
        self.has_type(n, cl(ty, ctx_env(0))).map_err(|e| *e)?;
        self.done();
        #[cfg(audit)]
        self.audit_root(n, up, ty);
        Ok(())
    }
    fn root(&mut self, n: u32, up: u32) -> R<()> {
        if self.ex.loose(n) != 0 {
            return reject("loose bound variable");
        }
        let set = crate::facts::lpset(n);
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
        debug_assert!(self.cl.chain.is_empty());
        self.cl.chain.truncate(0);
        self.cl.begin();
        unsafe { SP_MIN = self.stack_base - self.max_stack }
        kept_anew();
        Ok(())
    }
    fn done(&mut self) {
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
        unsafe { std::ptr::copy(slot(o.off) as *const [u32; 2], slot(off), o.len as usize) }
        *slot(off + o.len) = v;
        e2
    }
    /// e with the variable of the context at position d, the last one, as its new variable 0.
    #[inline(always)]
    fn under(&mut self, e: u32, d: usize) -> u32 {
        if e == ctx_env(d) {
            ctx_env(d + 1)
        } else {
            self.extend(e, *slot(d as u32))
        }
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
        *h = [c, s];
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
        if r.range == 0 {
            return CLOSED;
        }
        let i = r.mask.trailing_zeros();
        #[cfg(audit)]
        if top.0 != self.cl.chain.top() || r.range as usize > self.cl.chain.len() || i >= r.range as u32 {
            limit("AUDIT: a variable outside the context")
        }
        // no test: i < range, and range <= depth for every node below an accepted root: no binder is made over a body
        // with a full range (heap.rs), so ranges are exact there, the root's is 0, and each binder on the way down
        // takes one off and has pushed its cell. The word in front of the first cell is NO_CELL, no stamp, all the same
        unsafe { *top.0.sub(i as usize) }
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
        let s = unsafe { &mut *stamp(n) };
        if *s == k {
            #[cfg(audit)]
            self.audit_stamp(n, r);
            return false;
        }
        let old = std::mem::replace(s, k);
        #[cfg(audit)]
        walk_yes::stamped(n, old);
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
    #[inline(always)]
    fn low(&self, n: u32, d: u32) -> u32 {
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
        self.low_wide(n, d)
    }
    // Only wide composite expressions need the recursive frame and memo table.
    #[inline(never)]
    fn low_wide(&self, n: u32, d: u32) -> u32 {
        let r = nd(n);
        if crate::engine::sp_now() < unsafe { SP_MIN } {
            limit("too deep")
        }
        if let Some(&i) = kept().low.get(&two(n, d)) {
            return i;
        }
        // under one more binder; variable 0 there is asked for by nobody
        let under = |x: u32| match self.low(x, d + 1) {
            NONE32 => NONE32,
            i => i - 1,
        };
        // No child can supply an eligible index below d.
        let min_next = |i: u32, next: &dyn Fn() -> u32| if i == d { d } else { i.min(next()) };
        let i = match r.tag {
            APP => min_next(self.low(r.a, d), &|| self.low(r.b, d)),
            LAM | PI => min_next(self.low(r.a, d), &|| under(r.b)),
            LET => min_next(min_next(self.low(r.a, d), &|| self.low(r.b, d)), &|| under(r.c)),
            PROJ => self.low(r.c, d),
            _ => limit("a node with variables of a kind that has none"),
        };
        // true for the whole file, so it may stay from root to root; only its size is bounded
        if kept().low.len() >= 1 << 20 {
            kept().low.clear()
        }
        kept().low.insert(two(n, d), i);
        i
    }
    /// n was found well typed under the stamp `old`, another cell at its lowest loose variable. True: so it is under
    /// the cell `new`. Both contexts are gone down side by side, and each variable that matters, one of n or one that
    /// the type or value of such a variable names, has the same type and value there and here, as nodes. So the
    /// variables there go to the variables here at the same distance, and that map respects types: a well typed term
    /// stays well typed.
    #[inline(never)]
    pub(crate) fn moved(&self, r: &Rec, old: u32, new: u32) -> bool {
        if r.flags & F_WIDE != 0 {
            return false;
        }
        tick(0);
        let cells = &self.cl.cells;
        // the variables that matter; bit 0 is the pair of cells at hand
        let mut m = r.mask >> r.mask.trailing_zeros();
        let (mut x, mut y) = (old, new);
        // Rechecking a small open term costs less than following a long
        // chain of dependent let values. Exhaustion means a cache miss.
        let mut budget = 32;
        loop {
            if budget == 0 {
                return false;
            }
            budget -= 1;
            let (a, b) = (&cells[x as usize], &cells[y as usize]);
            if m & 1 != 0 {
                if a.dom != b.dom || a.val != b.val {
                    return false;
                }
                let (d, v) = (nd(a.dom), nd(a.val));
                if (d.flags | v.flags) & F_WIDE != 0 {
                    return false;
                }
                m = m >> 1 | d.mask | v.mask;
            } else {
                m >>= 1;
            }
            (x, y) = (a.next, b.next);
            // the same cells from here on, or nothing left to compare
            if x == y || m == 0 {
                break;
            }
            if x == 0 || y == 0 {
                return false;
            }
        }
        tick(1);
        true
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
        if r.tag == APP {
            return self.app(n);
        }
        self.stack()?;
        tick(2);
        match r.tag {
            LAM | PI => self.binders(n, r),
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
    /// A run of lambdas or of function types.
    fn binders(&mut self, n: u32, mut r: &Rec) -> W<()> {
        let _ = n;
        let d0 = self.cl.chain.len();
        let tag = r.tag;
        loop {
            self.see(r.a)?;
            self.is_type(r.a)?;
            self.cl.push(r.a, 0);
            let b = nd(r.b);
            if b.tag != tag {
                break;
            }
            if b.flags & F_CLEAN != 0 && !asks!(self) || !self.fresh(r.b, b, self.top()) {
                self.cl.chain.truncate(d0);
                return Ok(());
            }
            r = b;
        }
        self.see(r.b)?;
        if tag == PI {
            self.is_type(r.b)?
        }
        self.cl.chain.truncate(d0);
        Ok(())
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
    #[inline(never)]
    fn app(&mut self, n: u32) -> W<()> {
        self.stack()?;
        tick(2);
        let mut open = [std::mem::MaybeUninit::<u32>::uninit(); RUN];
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
                open[k & (RUN - 1)].write(m);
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
            if k == RUN {
                self.app(f)?;
                break;
            }
            m = f;
        }
        if k != 0 {
            // Every increment of k follows a write at that index. We stop
            // before a further iteration once k reaches RUN.
            self.arguments(n, unsafe { open[..k].assume_init_ref() })
        } else {
            Ok(())
        }
    }
    /// The arguments of n's spine that are not settled, outermost first: `list` has the applications. Each argument is
    /// walked unless it is a lambda, which is walked with the type it must have at hand, and has the type the function
    /// wants.
    #[inline(never)]
    fn arguments(&mut self, n: u32, list: &[u32]) -> W<()> {
        let mark = self.mark();
        let mut s = Spine { args: 0, done: 0, run: cl(0, 0), fun: cl(0, 0) };
        let top = self.top();
        for &m in list.iter().rev() {
            let r = nd(m);
            let a = nd(r.b);
            let under = a.tag == LAM || a.tag == LET;
            if !under {
                self.see_at(r.b, top)?
            }
            // one of the two types is not read off a constant: it may be a node of the context. `done` stays behind:
            // what `s` knows is not used for the next one
            if a.tag == APP && (r.c == 0 || a.c == 0) || (a.tag == CONST || a.tag == BVAR) && r.c == 0 {
                if self.pair_more(m) {
                    // a lambda at the head goes on being read as one; the type of the whole function is not wanted for
                    // the next argument
                    let g = if nd(r.a).tag == LAM {
                        cl(r.a, self.cl.here())
                    } else if s.done == r.a {
                        s.fun
                    } else {
                        cl(0, 0)
                    };
                    if m != n && g.n != 0 && nd(g.n).tag == LAM {
                        s.fun = self.apply(g, r.b);
                        s.run = cl(0, 0);
                        s.done = m;
                    }
                    continue;
                }
            }
            let f = nd(r.a);
            let td = if f.tag == APP || f.tag == CONST { f.c } else { 0 };
            if td != 0 && nd(td).tag == PI {
                // the common case: the domain is read off the type of the constant at the head
                let d = nd(td).a;
                let t = if bare(d) {
                    cl(d, 0)
                } else {
                    if s.args == 0 {
                        s.args = self.spine_env(nd(n).a)?
                    }
                    let o = *env(s.args);
                    let (e, _) = self.cl.new_env(0, o.ls);
                    unsafe { *env_at(e) = Env { off: o.off, len: nargs(r.a) as u32, ls: o.ls, pad: 0 } }
                    cl(d, e)
                };
                s.run.n = 0;
                s.fun.n = 0;
                if under {
                    self.has_type_under(r.b, t)?
                } else {
                    let mark = self.mark();
                    self.fits(r.b, t)?;
                    self.release(mark);
                }
            } else {
                self.argument(r, under, m != n, &mut s)?;
            }
            s.done = m;
        }
        self.release(mark);
        Ok(())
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
    fn has_type_under(&mut self, mut n: u32, mut t: Cl) -> W<()> {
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
                t = cl(q.b, self.under(p.e, d));
                n = r.b;
            } else if r.tag == LET {
                self.stack()?;
                // walked in this context: so its value has its type
                if self.fresh(n, r, self.top()) {
                    self.binding(r)?
                } else {
                    self.cl.push(r.a, r.b);
                }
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
    /// n, walked and no lambda or `let`, has the type t.
    #[inline]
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
            BVAR => self.cl.cells[self.cl.chain[self.cl.chain.len() - 1 - r.a as usize] as usize].dom,
            _ => 0,
        };
        if t != 0 && nd(t).tag == SORT {
            return Ok(());
        }
        self.is_type_slow(n)
    }
    #[inline(never)]
    fn is_type_slow(&mut self, n: u32) -> W<()> {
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
        let t = self.cl.cells[self.cl.chain[p] as usize].dom;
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
    #[inline(never)]
    fn equal_slow(&mut self, x: u64, y: u64) -> W<()> {
        let (x, y) = (cl(x as u32, (x >> 32) as u32), cl(y as u32, (y >> 32) as u32));
        let mut key: Key = [0; WORDS];
        let at = if self.question(x, y, &mut key) {
            #[cfg(audit)]
            self.audit_question(x, y, &key);
            let at = place(&key);
            if alike(&key, at) {
                #[cfg(audit)]
                self.audit_eq("asked before", x, y);
                if !asks!(self) {
                    return Ok(());
                }
            }
            Some(at)
        } else {
            None
        };
        let m = self.mark();
        tick(4);
        let yes = self.walk_eq(x, y);
        walk_eq::pairs(yes);
        #[cfg(audit)]
        if !walk_yes::inside() {
            self.audit_walk(x, y)
        }
        if yes {
            self.audit_eq("walk", x, y);
            if let Some(at) = at {
                *at = key
            }
            self.release(m);
            return Ok(());
        }
        self.release(m);
        #[cfg(walkonly)]
        return if walk_eq::count_only() { Ok(()) } else { no(MISMATCH) };
        #[allow(unreachable_code)]
        let r = self.conv(x, y);
        self.release(m);
        if !r? {
            return no(MISMATCH);
        }
        if let Some(at) = at {
            *at = key
        }
        Ok(())
    }

    // ---------------------------------------------------------------------------------------- questions met again
    /// Writes the question "are x and y equal", two closures of the present context, into `key`: equal words are the
    /// same question, whatever the context is. A file node read in the context is written as itself and the cell at its
    /// lowest loose variable: the cell says what is below it and how deep it lies, so it says what each variable of the
    /// node is (the same words as in `STAMPS`). An environment is written as its levels and those of its slots that the
    /// node reads. False: too long, or an environment in an environment.
    #[inline(always)]
    fn question(&self, x: Cl, y: Cl, key: &mut Key) -> bool {
        // the nodes named, or-ed together
        let mut all = 0;
        let mut n = HEAD;
        let Some((i, a)) = self.half(x, key, &mut n, &mut all) else { return false };
        let Some((j, b)) = self.half(y, key, &mut n, &mut all) else { return false };
        // the engine's nodes keep their numbers for one era; those of the file have lower numbers
        let era = if all >= E0 { self.ex.era } else { 0 };
        if era >> 29 != 0 {
            return false;
        }
        key[0] = two(x.n, a);
        key[1] = two(y.n, b);
        key[2] = two(era << 2 | (i as u32) << 1 | j as u32, n as u32);
        true
    }
    /// One side: whether it is read in an environment, and the word beside its node: the substitution of that
    /// environment, or the cell.
    #[inline(always)]
    fn half(&self, x: Cl, key: &mut Key, n: &mut usize, all: &mut u32) -> Option<(bool, u32)> {
        // Environment IDs are multiples of EU. Zero and all context IDs form a prefix.
        if x.e <= ctx_env(DEPTH) || x.n == 0 {
            let v = self.word([x.n, x.e], all);
            return if v == NONE { None } else { Some((false, (v >> 32) as u32)) };
        }
        let r = nd(x.n);
        let mut m = r.mask;
        if r.flags & F_WIDE != 0 || *n + m.count_ones() as usize > WORDS {
            return None;
        }
        *all |= x.n;
        let v = env(x.e);
        // not wide: the range is at most 64 and the mask exact, so each bit is a variable of x.n; a closure's
        // environment has them all
        #[cfg(audit)]
        if r.range as u32 > v.len {
            limit("AUDIT: a variable outside its environment")
        }
        let last = v.off + v.len - 1;
        while m != 0 {
            let v = self.word(*slot(last - m.trailing_zeros()), all);
            m &= m - 1;
            if v == NONE {
                return None;
            }
            // there is room for all of them
            unsafe { *key.get_unchecked_mut(*n) = v }
            *n += 1;
        }
        Some((true, if r.flags & F_LP != 0 { v.ls } else { 0 }))
    }
    /// A slot: (0, the variable's cell), (closed node, 0) or (open node, the cell at its lowest loose variable).
    #[inline(always)]
    fn word(&self, [n, e]: [u32; 2], all: &mut u32) -> u64 {
        let r = nd(n);
        *all |= n;
        let len = self.cl.chain.len() as u32;
        let at = if r.range != 0 {
            // variable i of the first cells; any other environment has a higher number
            let l = ctx_len(e);
            if l > len {
                return NONE;
            }
            l.wrapping_sub(1 + r.mask.trailing_zeros())
        } else if n != 0 {
            return if r.flags & F_LP != 0 && env(e).ls != 0 { NONE } else { n as u64 };
        } else {
            e
        };
        if at >= len {
            return NONE;
        }
        two(n, self.cl.chain[at as usize])
    }
}

/// A question: two nodes with a word each, what kinds the two words are and the length; then slots, a node and a cell
/// in each word; zeros.
const HEAD: usize = 3;
// Keep an entire key in one 64-byte cache line. Longer questions
// take the uncached path in equal_slow. No payload is truncated.
const WORDS: usize = 8;
type Key = [u64; WORDS];
/// No variable, no node.
const NONE32: u32 = u32::MAX;
/// No word: no cell has this number.
const NONE: u64 = u64::MAX;
#[inline(always)]
fn two(a: u32, b: u32) -> u64 {
    a as u64 | (b as u64) << 32
}
const PLACES: usize = if cfg!(tiny) { 2 } else { 1 << 20 };
/// Questions of this run that were answered with yes; all zero: none (a question has a length). An entry is compared
/// whole.
#[repr(align(64))]
struct AlignedKeys([Key; PLACES]);
static mut ASKED: AlignedKeys = AlignedKeys([[0; WORDS]; PLACES]);
#[inline(always)]
fn place(key: &Key) -> &'static mut Key {
    // Every occupied word must match, including the length and era.
    use std::arch::x86_64::_mm_crc32_u64;
    // Fold the padded halves before hashing. Even if two different
    // questions select the same bucket, alike checks every occupied word.
    let mut h = 0;
    for i in 0..4 {
        h = unsafe { _mm_crc32_u64(h, key[i] ^ key[i + 4]) };
    }
    unsafe { &mut *std::ptr::addr_of_mut!(ASKED.0[h as usize & (PLACES - 1)]) }
}
#[inline(always)]
fn alike(a: &Key, b: &Key) -> bool {
    // The first four words include the length. Both keys are zero-padded,
    // so once this group matches a short question has no remaining payload.
    if a[..4] != b[..4] {
        return false;
    }
    if a[2] >> 32 <= 4 {
        return true;
    }
    a[4..] == b[4..]
}

#[cfg(test)]
mod key_tests {
    use super::{alike, Key, HEAD, WORDS};

    #[test]
    fn exact_even_on_bucket_collision() {
        for len in HEAD..=WORDS {
            let mut a: Key = [0; WORDS];
            a[2] = (len as u64) << 32;
            assert!(alike(&a, &a));
            for i in 0..len {
                let mut b = a;
                b[i] ^= 1;
                assert!(!alike(&a, &b));
            }
            let mut b = a;
            b[2] = (if len == HEAD { HEAD + 1 } else { len - 1 } as u64) << 32;
            assert!(!alike(&a, &b));
        }
    }
}
