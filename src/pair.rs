//! Checks and equalities settled by compiled programs. Every answer is "yes" or "I do not know".
//!
//! At an application n = `f x` whose function's type is known from the constant at its head, the type rules ask: is the
//! type of x equal to the domain A that f wants? A is a node of the constant's type and is read under the arguments and
//! levels of f; the type B of x is a node of another constant's type under the arguments of x, or the domain of a
//! variable of the context. For each pair (A, B) of nodes `pair_compile` makes one program, once, and `settle` runs it
//! for each pair of spines (`pair_code`).
//!
//! **What a yes means.** For every context in which f and x are well typed: A under f's spine and B under x's are the
//! same term, but for (1) arguments that are proofs for every value of the levels, where the constant, its levels and
//! all other arguments agree (conditions 15, 16), and (2) levels that are equal for every value of the parameters. No
//! unfolding, no beta, no eta: what would need them is not known here. Nothing a program tests depends on the
//! declaration that is being checked: its constants are visible for good, its level parameters are found by name in the
//! spine's own list, and different ids never mean "different". So the answer may be kept with the node.
#[cfg(audit)]
#[path = "pair_audit.rs"]
mod audit;
#[cfg(audit)]
#[path = "judge.rs"]
mod judge;
#[path = "pair_code.rs"]
mod code;
#[cfg(any(audit, tiny))]
pub use code::nodes_that_stay;
pub use code::{BELOW, CODE, WIN_AT, WIN_BYTES};
#[path = "pair_compile.rs"]
mod compile;
#[path = "pair_run.rs"]
mod run;
#[path = "pair_one.rs"]
pub mod one;
#[path = "pair_dom.rs"]
mod dom;
#[path = "pair_tele.rs"]
pub mod tele;
use crate::clo::*;
use crate::heap::*;
use crate::kernel::*;
use crate::level::LNode;
use code::*;

// What the machine code does not do itself, called from there: r is the record of the node where it is.
/// This node is for the plain code.
#[inline(never)]
unsafe extern "C" fn plain(k: *mut Kernel, r: *mut Rec) {
    let k = the_kernel(k);
    k.pair_node(id_at(r))
}
#[inline(always)]
fn id_at(r: *const Rec) -> u32 {
    ((r as usize - BASE) / (32 / NU as usize)) as u32
}
#[inline(always)]
fn key_of(r: &Rec) -> u64 {
    (nd(nd(r.a).c).a as u64) << 32 | nd(r.b).c as u64
}
/// 0: no program. 1: the front is invalid. Otherwise the entry in the front's encoding.
/// A later miss in this front may already have a program from an earlier lane.
#[inline(never)]
unsafe extern "C" fn miss(k: *mut Kernel, r: *mut Rec) -> usize {
    let k = the_kernel(k);
    let key = key_of(&*r);
    if !again(key) {
        return 0;
    }
    let ep = place(key);
    if (*ep).key != key {
        *ep = k.pair_compile(key, (*r).a, (*r).b);
        // A flush invalidates all lanes. For a single slot the caller checks
        // whether any remaining hit actually uses the overwritten slot.
        if run::FRONT.moved != 0 {
            return 1;
        }
    }
    ep as usize - std::ptr::addr_of_mut!(CACHE.e) as usize + 31
}
/// The terms hold, and more is left (`left`).
#[inline(never)]
unsafe extern "C" fn settled(k: *mut Kernel, r: *mut Rec, why: u64) {
    let k = the_kernel(k);
    let (f, x) = ((*r).a, (*r).b);
    if left(k, why, key_of(&*r), f, x) {
        (*r).flags |= F_ARG | nd(f).flags & nd(x).flags & F_CLEAN
    }
}
/// Called once, when the tables are there: the machine code goes through nodes before any program is made.
pub fn open() {
    st();
}
/// n is clean, and its type is a sort in every context and for all levels: it may stand as the type of a binder.
#[inline(always)]
fn is_type(n: u32) -> bool {
    let r = nd(n);
    match r.tag {
        // a clean Pi has types on both sides
        SORT | PI => true,
        APP | CONST if r.c != 0 => {
            let t = nd(r.c);
            t.tag == SORT
                || t.tag == BVAR && {
                    // the type of n is one of its arguments: a sort, written there
                    let mut x = n;
                    let mut i = t.a;
                    while i > 0 && nd(x).tag == APP {
                        x = nd(x).a;
                        i -= 1
                    }
                    nd(x).tag == APP && nd(nd(x).b).tag == SORT
                }
        }
        _ => false,
    }
}
impl Kernel {
    /// Nodes first .. last are new, or their td is: settle what needs no context, and set `F_ARG` and `F_CLEAN`.
    ///
    /// **Theorem.** Let n be a node with `F_CLEAN`, G a context in which every loose variable of n is bound, and let
    /// every level parameter below n be a parameter of the declaration. Then n is well typed in G. If n is a Pi, its
    /// type is a sort.
    /// *Proof*, by induction on the id (children have smaller ids, their flag was set before n's):
    /// - a variable is bound; a sort has a type; a literal is clean only if its type was known to be the genuine one
    ///   (condition 29);
    /// - a constant is clean only if td != 0: it is declared, before this moment, with as many levels as the node gives
    ///   it (13);
    /// - `f x`: f and x are clean, so well typed in G. `F_ARG` says that f's type is a Pi (td of f) whose domain equals
    ///   the type of x in every such context;
    /// - `fun (x : A) => b`: A is clean, so well typed in G, and `is_type` says that its type is a sort; b is clean and
    ///   G, x : A binds its variables;
    /// - `(x : A) -> B`: the same, and B's type is a sort too;
    /// - `let` and projections are never clean.
    ///
    /// What is left to the declaration is just the two premises: nothing loose at the root, level parameters among its
    /// own. Equality with an expected type is owed at each use: a clean lambda says nothing about the type somebody
    /// wants it to have (5). Nothing here is ever taken back: constants stay visible, and a rejection ends the run.
    ///
    /// The machine code goes through the nodes and does what is frequent; what it stops at is done here, and it goes
    /// on.
    pub fn pair_block(&mut self, first: u32, last: u32) {
        if cfg!(audit) && last != self.facts.done {
            limit("AUDIT: pair: a block that does not end where the lines that have begun do")
        }
        unsafe { code::BEGUN = last }
        #[cfg(audit)]
        unsafe {
            audit::map_engine_below(self.ex.neng)
        }
        #[cfg(audit)]
        let by_plain = if asks!(self) { self.pair_block_plain(first, last) } else { vec![] };
        unsafe { run::lke_pair_block(rec(last), (first as i64 - last as i64) * (32 / NU as i64), self) };
        #[cfg(audit)]
        for (n, f) in ids(first, last).zip(by_plain) {
            let r = nd(n);
            if r.flags == f {
                continue;
            }
            if (r.flags ^ f) & !(F_ARG | F_CLEAN) != 0 {
                limit(&format!("AUDIT: pair: node {n} has the flags {:x}, by the plain code {f:x}", r.flags))
            }
            // Asked at one moment both say the same (`twin_block`), but between the two passes the tables move, and
            // "not known" may become yes: a program lost its place and is made again for another asker, whose head has
            // a level parameter in another slot (`pcell`); or `lift_eq`, out of steps the first time, finds pairs in
            // LIFT that were proven since. So a yes of the machine code alone is no error, but nobody has judged it
            // yet.
            let x = nd(r.b);
            if r.flags & !f & F_ARG != 0 {
                let b = match x.tag {
                    APP | CONST if x.c != 0 => x.c,
                    SORT => dom::LEVEL,
                    NAT | STR | BYTES => dom::LITERAL,
                    _ => {
                        limit(&format!("AUDIT: pair: node {n} is settled, and the type of its argument is not at hand"))
                    }
                };
                if r.tag != APP || r.c == 0 {
                    limit(&format!("AUDIT: pair: node {n} is settled, and there is nothing to settle"))
                }
                audit::cross().alone += 1;
                self.audit_judge((nd(nd(r.a).c).a as u64) << 32 | b as u64, audit::Ask { f: r.a, x: r.b, dom: 0 });
            }
            // clean by the machine code alone: the plain code must say so too, now that the flags of the children are
            // what they are
            if r.flags & !f & F_CLEAN != 0 {
                unsafe { (*rec(n)).flags &= !F_CLEAN }
                self.pair_node(n);
                if nd(n).flags & F_CLEAN == 0 {
                    limit(&format!("AUDIT: pair: node {n} is clean by the machine code alone"))
                }
            }
        }
        #[cfg(audit)]
        if !asks!(self) {
            self.pair_block_others(first, last)
        }
        // once, when the file has shown enough terms
        #[cfg(audit)]
        if audit::cross().fuzzed == 0 && last > id_of(30_000) {
            self.audit_fuzz(last)
        }
    }
    /// The audit build goes through the nodes with the plain code first, which asks the judge. Here are the flags it
    /// sets; they are taken back, and the machine code has to set the same.
    #[cfg(audit)]
    fn pair_block_plain(&mut self, first: u32, last: u32) -> Vec<u8> {
        for n in ids(first, last) {
            self.pair_node(n)
        }
        ids(first, last)
            .map(|n| unsafe {
                let f = &mut (*rec(n)).flags;
                std::mem::replace(f, *f & !(F_ARG | F_CLEAN))
            })
            .collect()
    }
    /// One node, in plain code.
    fn pair_node(&mut self, n: u32) {
        let (nat, string, bytes) = (self.pre.nat, self.pre.string, self.pre.byte_array);
        let clean = |n: u32| nd(n).flags & F_CLEAN != 0;
        let r = nd(n);
        let ok = match r.tag {
            APP => {
                if r.c == 0 {
                    return;
                }
                if r.flags & F_ARG == 0 {
                    if !self.settle_node(r) {
                        return;
                    }
                    set_arg(n);
                }
                nd(r.a).flags & nd(r.b).flags & F_CLEAN != 0
            }
            CONST => {
                if r.b != 0 {
                    self.see_const(n)
                } else if r.a == nat {
                    st().lits[0] = n
                } else if r.a == string {
                    st().lits[1] = n
                } else if r.a == bytes {
                    st().lits[2] = n
                }
                r.c != 0
            }
            BVAR => {
                if (r.a as usize) < BVS {
                    unsafe {
                        if BV.0[r.a as usize] == 0 {
                            BV.0[r.a as usize] = n
                        }
                    }
                }
                true
            }
            SORT => true,
            PI => clean(r.a) && clean(r.b) && is_type(r.a) && is_type(r.b),
            LAM => clean(r.a) && clean(r.b) && is_type(r.a),
            NAT => self.pre.nat_ok,
            STR => self.pre.string_ok,
            BYTES => self.pre.bytes_ok,
            _ => false,
        };
        #[cfg(audit)]
        if ok && r.tag == CONST {
            audit::cross().consts.push(n)
        }
        if ok {
            set_clean(n)
        }
    }
    /// The own check of an application whose td is known.
    #[inline(always)]
    fn settle_node(&mut self, r: &Rec) -> bool {
        let x = nd(r.b);
        let b = match x.tag {
            APP | CONST if x.c != 0 => x.c,
            SORT => {
                let l = self.lv.mk(LNode::Succ(x.a));
                let l = self.lv.canon(l);
                if l >= NOLEVEL {
                    return false;
                }
                l << 2 | dom::LEVEL
            }
            NAT | STR | BYTES => {
                let (ok, i) = match x.tag {
                    NAT => (self.pre.nat_ok, 0),
                    STR => (self.pre.string_ok, 1),
                    _ => (self.pre.bytes_ok, 2),
                };
                let t = st().lits[i];
                if !ok || t == 0 {
                    return false;
                }
                t | dom::LITERAL
            }
            _ => return false,
        };
        let s = st();
        if COUNT {
            s.st.asked += 1
        }
        // td != 0: the type of f is a manifest Pi
        let a = nd(nd(r.a).c).a;
        let yes = unsafe { settle(self, (a as u64) << 32 | b as u64, r.a, r.b) };
        if COUNT {
            s.st.settled += yes as u64
        }
        #[cfg(audit)]
        self.audit_ask((a as u64) << 32 | b as u64, audit::Ask { f: r.a, x: r.b, dom: 0 }, yes);
        yes
    }
    /// r is an APP of the file, its argument is the variable i, and its function is well typed in the present context.
    /// True: the variable has the type the function wants. Other arguments were asked for when they were read
    /// (`F_ARG`).
    #[inline(always)]
    pub fn pair_var(&mut self, r: &Rec, i: u32) -> bool {
        // what the caller knows
        #[cfg(any(audit, tiny))]
        if r.tag != APP || nd(r.b).tag != BVAR || nd(r.b).a != i {
            limit("AUDIT: pair_var is asked about something else")
        }
        let top = self.cl.chain.len();
        if r.c == 0 || i as usize >= top {
            return false;
        }
        // the variable's type is its cell's domain, read in the context below the cell: its variable j is variable i +
        // 1 + j here
        let cell = unsafe { *self.cl.chain.as_ptr().add(top - 1 - i as usize) };
        let t = self.cl.cells[cell as usize].dom;
        if !is_file(t) {
            return false;
        }
        // r.c != 0: the type of f is a manifest Pi
        let a = nd(nd(r.a).c).a;
        let yes = unsafe { self.one_sided::<false>(r.a, a, t, i + 1) };
        if COUNT {
            st().st.ctx += 1;
            st().st.ctx_settled += yes as u64;
        }
        #[cfg(audit)]
        {
            let key = (a as u64) << 32 | (t | dom::CONTEXT) as u64;
            if asks!(self) || self.audit_mine(key) {
                let q = audit::Ask { f: r.a, x: i, dom: t };
                // the judge's wrong questions go through `audit_run`: it must ask what is asked here
                if self.audit_run(key, q) != yes {
                    limit("AUDIT: pair: the walk and the audit ask differently about a variable")
                }
                self.audit_ask(key, q, yes);
            }
        }
        yes
    }
    /// True: the two well typed closures are equal.
    #[inline]
    pub fn pair_eq(&mut self, _x: Cl, _y: Cl) -> bool {
        false
    }

    /// Counts of this module on the error channel, when `LKE_PAIR` is set.
    pub fn pair_report(&self) {
        if std::env::var_os("LKE_PAIR").is_some() {
            eprintln!(
                "pair: {:?} words {}",
                st().st,
                st().clen
            );
            #[cfg(audit)]
            {
                let c = audit::cross();
                eprintln!(
                    "audit: moved: places {}, both sides moved {}, asked {} yes {}, wrong questions {} yes {}",
                    c.placed, c.both, c.more, c.more_yes, c.moved, c.moved_yes
                );
                eprintln!("audit: judged {}; by the machine code alone {}; crossed {} yes {}; tweaked {} yes {}; mixed {} yes {}; fuzzed {} yes {}; twisted {} yes {}", c.judged, c.alone, c.crossed, c.crossed_yes, c.tweaked, c.tweaked_yes, c.mixed, c.mixed_yes, c.fuzzed, c.fuzzed_yes, c.twisted, c.twisted_yes);
                eprintln!("audit: programs by hand: the same answer {}, the run says no and by hand yes {}, not known by hand {}", c.by_hand, c.by_hand_more, c.by_hand_open)
            }
        }
    }
}
