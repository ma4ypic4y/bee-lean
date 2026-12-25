//! The second look: a number that Lean's kernel refuses, behind a step that we do not make.
//!
//! The walk and the engine find two terms equal by the letters, by arguments, by memos, where Lean's kernel opens a
//! definition first and meets a power or a product on the way that it refuses to compute, and with it the file
//! (nine classes of such files are known). So a pair that was found equal and that reaches a literal over 2^24
//! (`heap::F_BIG`) is asked once more by the plain rules, strictly in the order of Lean's kernel (`Exprs::in_order`) and
//! with every shortcut of ours off (`Exprs::look`). Nothing that comes of it counts but a refused number: it can only turn
//! a yes into "not decided" (exit 2 at the end of the file), never give a yes. It ends after a number of steps, words of
//! numbers and nodes, and then it has said nothing.
//!
//! What it does not see: a number built of literals that are all small; one behind more than `STEPS` steps; one that
//! stands only in the type of an axiom or of an earlier theorem; one behind a longer number that Lean's kernel does
//! compute, or behind all the work that the looks of a run may do (`ALL`); where a step brings two terms to the same
//! letters (`look_met`), one behind a second field or a second recursor.
use crate::clo::{ctx_env, entry, env, Cl};
use crate::defeq::{pair_key, Out};
use crate::heap::*;
use crate::kernel::*;
use crate::nat::Nat;
use crate::prelude::Op;

/// `Kernel::guard`'s steps for one look. O1's files need 31 to 100.
const STEPS: u64 = 100;
/// So many words of numbers that an operation reads or writes are a step, and 16 products of two words are a word.
const WORDS: u64 = 1 << 12;
/// Closures written out as terms before a look, both sides together.
pub const WRITTEN: i64 = 1 << 12;
/// Places in environments that are asked for a large number, for one pair, before it is looked at without an answer.
const SEEN: u32 = 1 << 12;
/// Pairs of nodes, and variables followed, to see whether two closures have the same letters.
const LETTERS: u32 = 256;
/// So many forms the looks remember, over the declarations, 256 words of a number for one.
const KEPT: usize = 1 << 14;
/// Nodes that a look may make.
const NODES: u32 = 1 << 16;
/// What all looks of a run may cost together. A node made is 1, and so are a closure written out, 16 places of an
/// environment that are gone over, a node visited to look for a variable, to put terms in, to lift or
/// to bind, an argument of a spine that is read or written; a node visited to put levels in is 8, a word of
/// a long number is 8, a step is `STEP`. Each loop that exists only for the looks charges here (`look_spent`). When it is spent no look begins any more and every yes stands; nothing ends by it.
const ALL: u64 = 7 << 24;
const STEP: u32 = 8;
/// No look begins while the engine has so many nodes, 32 bytes each, that go only after the declaration.
/// The nodes retained from earlier declarations must leave room for every
/// new declaration to start with the same arithmetic checks available.
const CROWD: u32 = E_KEEP + (1 << 24);
const _: () = assert!(CROWD > E_KEEP && CROWD < E_MAX);
/// Binders that a look may open, at the most: more variables at once than `SERIALS` end the run.
const OPENED: u32 = 2 * STEPS as u32;

/// Do the two closures stand for the same letters? False also when that takes more than `left` pairs, or when a variable of
/// the context has a value. `Cl::k` binders were entered on each side: a variable below them is the binder itself.
fn same_letters(mut x: Cl, mut y: Cl, left: &mut u32) -> bool {
    for c in [&mut x, &mut y] {
        // one step for each variable is part of the pair, more are paid for
        let mut more = 0;
        while c.n != 0 && nd(c.n).tag == BVAR && nd(c.n).a >= c.k {
            if c.e == 0 || *left < more {
                return false;
            }
            *left -= more;
            more = 1;
            let [n, e] = entry(c.e, nd(c.n).a - c.k);
            *c = Cl { n, e, k: 0 }
        }
    }
    if x.n == 0 || y.n == 0 {
        return x.n == y.n && x.e == y.e;
    }
    let (r, s) = (nd(x.n), nd(y.n));
    if x.n == y.n && (r.range == 0 && r.flags & F_LP == 0 || x.e == y.e && x.k == y.k) {
        return true;
    }
    if r.tag != s.tag || *left == 0 {
        return false;
    }
    *left -= 1;
    let sub = |c: Cl, n: u32, k: u32| Cl { n, e: c.e, k: c.k + k };
    let mut both = |m: u32, n: u32, k: u32| same_letters(sub(x, m, k), sub(y, n, k), left);
    match r.tag {
        // a variable of a binder that both sides entered
        BVAR => r.a == s.a,
        APP => both(r.a, s.a, 0) && both(r.b, s.b, 0),
        LAM | PI => both(r.a, s.a, 0) && both(r.b, s.b, 1),
        LET => both(r.a, s.a, 0) && both(r.b, s.b, 0) && both(r.c, s.c, 1),
        PROJ => r.a == s.a && r.b == s.b && both(r.c, s.c, 0),
        SORT | CONST => r.a == s.a && r.b == s.b && ((r.flags | s.flags) & F_LP == 0 || env(x.e).ls == env(y.e).ls),
        _ => x.n == y.n,
    }
}
/// Products of two words in a product of two numbers of n words, about (`nat.rs`: Karatsuba's way).
fn products(mut n: u64) -> u64 {
    let mut k = 1;
    while n > 32 {
        (n, k) = (n / 2 + 1, 3 * k)
    }
    k * n * n
}
/// The same term, whatever the numbers of its nodes; makes no node, unlike `Kernel::same_term`.
#[cfg_attr(not(audit), allow(dead_code))]
fn one_term(a: ExprId, b: ExprId, seen: &mut std::collections::HashSet<(u32, u32)>) -> bool {
    if a == b || seen.contains(&(a, b)) {
        return true;
    }
    crate::tables::deep();
    let (r, s) = (nd(a), nd(b));
    let same = r.tag == s.tag
        && match r.tag {
            APP | LAM | PI => one_term(r.a, s.a, seen) && one_term(r.b, s.b, seen),
            LET => one_term(r.a, s.a, seen) && one_term(r.b, s.b, seen) && one_term(r.c, s.c, seen),
            PROJ => r.a == s.a && r.b == s.b && one_term(r.c, s.c, seen),
            CELL => false,
            // the third word of a constant is no content (`key_c`)
            _ => r.a == s.a && r.b == s.b && crate::heap::key_c(r) == crate::heap::key_c(s),
        };
    if same {
        seen.insert((a, b));
    }
    same
}
impl Kernel {
    /// x and y, closures of the present context, have been found equal.
    #[cold]
    #[inline(never)]
    pub(crate) fn look_at(&mut self, x: Cl, y: Cl) {
        if !self.may_look() {
            return;
        }
        let mut seen = SEEN;
        let none = !self.env.big_late && !self.shows_big(x, 4, &mut seen) && !self.shows_big(y, 4, &mut seen);
        if seen < SEEN / 2 {
            self.look_spent((SEEN - seen) / 16)
        }
        if none {
            return;
        }
        // to write them out costs as much as the look: half of the pairs have the same letters
        let mut left = LETTERS;
        let same = same_letters(x, y, &mut left);
        self.look_spent((LETTERS - left) / 4);
        if same && !cfg!(audit) {
            return;
        }
        let made = self.ex.neng;
        let pair = self.written_pair(x, y);
        self.look_spent(self.ex.neng.wrapping_sub(made) / NU);
        if let Some([a, b]) = pair {
            // two nodes can stand for one term (`Kernel::same_term`), so not by their numbers
            if same && !one_term(a, b, &mut Default::default()) {
                crate::heap::limit("AUDIT: a look left out for two terms that have not the same letters")
            }
            self.look_nodes(a, b)
        }
    }
    /// May the term that x stands for have F_BIG? Its node and what its variables stand for; below so many environments,
    /// and after so many places in them: yes.
    fn shows_big(&self, x: Cl, left: u32, seen: &mut u32) -> bool {
        if x.n == 0 {
            let val = self.cl.cells[self.cl.chain[x.e as usize] as usize].val;
            return val != 0 && (left == 0 || self.shows_big(Cl { n: val, e: ctx_env(x.e as usize), k: 0 }, left - 1, seen));
        }
        let r = nd(x.n);
        if r.flags & F_BIG != 0 {
            return true;
        }
        if r.range == 0 || x.e == 0 {
            return false;
        }
        let wide = r.range as u32 > crate::heap::MASK_BITS;
        let n = env(x.e).len.min(r.extent());
        if left == 0 || n > *seen {
            return true;
        }
        *seen -= n;
        let mut at = |i| {
            let [n, e] = entry(x.e, i);
            self.shows_big(Cl { n, e, k: 0 }, left - 1, seen)
        };
        if wide {
            return (0..n).any(at);
        }
        let mut m = r.mask;
        while m != 0 && m.trailing_zeros() < n {
            if at(m.trailing_zeros()) {
                return true;
            }
            m &= m - 1
        }
        false
    }
    fn may_look(&self) -> bool {
        #[cfg(audit)]
        if self.en.ask.on {
            return false;
        }
        // What goes down a term by calling itself (`subst.rs`) ends the run where the stack is full. A look has half of it
        // at least: as much as all of R1 had
        let left = crate::engine::sp_now().saturating_sub(self.stack_base - self.max_stack);
        !(self.ex.look || self.ex.quiet || self.ex.in_order || self.ex.refused)
            && left > self.max_stack / 2
            && self.ex.spent.get() < ALL
            && self.ex.made() < CROWD
    }
    /// The same for two terms.
    #[cold]
    #[inline(never)]
    pub(crate) fn look_nodes(&mut self, a: ExprId, b: ExprId) {
        let big = self.env.big_late || (nd(a).flags | nd(b).flags) & F_BIG != 0;
        if a == b || !big || !self.may_look() {
            return;
        }
        self.e_era();
        if self.look_sig != self.en.sig || self.look_c.whnf.len() + self.look_c.step.len() + (self.look_c.big_nat_limbs >> 8) > KEPT
        {
            self.looks_end();
            self.look_sig = self.en.sig
        }
        // new variables get numbers over all that the terms and the context have
        let depth = self.depth.max(self.cl.chain.len() as u32).max(nd(a).cell.max(nd(b).cell) as u32);
        if depth + OPENED >= SERIALS || !self.looked.insert((a, b)) {
            return;
        }
        #[cfg(audit)]
        let before = self.beside_a_look();
        let standing = self.standing();
        let ex = &mut self.ex;
        let was = (ex.unknown, ex.refusals, self.depth, self.steps, self.max_steps);
        let made = ex.neng;
        (ex.look, ex.in_order, ex.room) = (true, true, made.saturating_add(NODES * NU));
        (self.depth, self.steps, self.max_steps) = (depth, 0, STEPS);
        // the plain rules do not ask the engine (a build for tests)
        let judge = std::mem::replace(&mut self.en.judge, true);
        // the memos of the run may say of a term that it is done where a number was refused: a look has its own
        std::mem::swap(&mut self.c, &mut self.look_c);
        // yes, no, too much: all the same, but a refused number has been noted (`Exprs::refused`)
        let _ = self.def_eq(a, b);
        std::mem::swap(&mut self.c, &mut self.look_c);
        self.en.judge = judge;
        standing(self);
        let steps = self.steps.min(STEPS + 1) as u32;
        let ex = &mut self.ex;
        (ex.look, ex.room) = (false, u32::MAX);
        (ex.unknown, ex.refusals, self.depth, self.steps, self.max_steps) = was;
        self.look_spent(self.ex.neng.wrapping_sub(made) / NU + STEP * steps);
        #[cfg(audit)]
        if before != self.beside_a_look() {
            crate::heap::limit("AUDIT: a look left something behind")
        }
    }
    /// All that a look puts back, with the sizes of what it may not touch.
    #[cfg(audit)]
    fn beside_a_look(&self) -> impl PartialEq {
        let (ex, c) = (&self.ex, &self.c);
        let sizes = [c.whnf.len(), c.step.len(), c.neq.len(), c.asked.len(), c.eq_parent.len(), c.big_nat_limbs, self.cl.chain.len(), self.en.pairs.len()];
        let flags = [ex.look, ex.in_order, ex.unsure, ex.unknown, ex.watch, self.en.judge, self.en.over, self.en.hit];
        (sizes, flags, [ex.room, self.depth, ex.quiet as u32], [self.steps, self.max_steps, ex.refusals as u64, ex.clean as u64], crate::defeq::budget())
    }
    /// Work of the looks that is no step: nodes made, closures written out, 16 places of an environment for one.
    pub(crate) fn look_spent(&mut self, n: u32) {
        self.ex.spent.set(self.ex.spent.get() + n as u64)
    }
    /// The same for nodes that a look goes over and that may stand there already: a spine that is read or written, a node
    /// that is visited to put terms in, to lift or to bind. What is new pays once more (`look_nodes`).
    #[inline(always)]
    pub(crate) fn look_visit(&self, n: usize) {
        if self.ex.look {
            self.ex.spent.set(self.ex.spent.get() + n as u64)
        }
    }
    /// What the looks remember is forgotten.
    pub(crate) fn looks_end(&mut self) {
        self.looked.clear();
        self.look_c.clear()
    }
    /// `def_eq` for those who ask it for themselves: a yes gets its look.
    pub(crate) fn def_eq_looked(&mut self, a: ExprId, b: ExprId) -> R<bool> {
        let r = self.def_eq(a, b)?;
        if r {
            self.look_nodes(a, b)
        }
        Ok(r)
    }
    /// Fields at the head of both sides, asked of Lean's kernel: what it does before it
    /// opens anything else. Some: these two are a new question.
    /// 1. With arguments behind both: it reads both fields to the end, whatever structures they are fields of, and only then
    ///    compares or computes. One side alone would be ahead: an operation on closed terms there is computed.
    /// 2. The same field of two structures, no arguments: it opens the higher structure, until both fields can be read. What
    ///    is stuck before that goes on as it stands. Two structures under one definition with a height it compares by their
    ///    arguments, but only when it has not read one of the two fields before, anywhere in the declaration: it remembers
    ///    that. A look does not know what was read before it, so a number that is refused there says nothing.
    pub(crate) fn look_field(&mut self, a: ExprId, b: ExprId) -> R<Option<[ExprId; 2]>> {
        let (Node::Proj(..), Node::Proj(..)) = (self.node(self.head(a)), self.node(self.head(b))) else {
            return Ok(None);
        };
        if let (Node::App(..), Node::App(..)) = (self.node(a), self.node(b)) {
            let read = [self.whnf_core_fast(a, false)?, self.whnf_core_fast(b, false)?];
            return Ok((read != [a, b]).then_some(read));
        }
        let (Node::Proj(s, i, x), Node::Proj(t, j, y)) = (self.node(a), self.node(b)) else {
            return Ok(None);
        };
        if s != t || i != j {
            return Ok(None);
        }
        let mut of = [x, y];
        loop {
            self.guard()?;
            let mut read = [a, b];
            let mut open = [false; 2];
            for k in 0..2 {
                of[k] = self.whnf_core_fast(of[k], true)?;
                // the field alone: two that are the same letters are equal before anything in them is reduced
                match self.reduce_proj(i, of[k])? {
                    Some(f) => read[k] = f,
                    None => (read[k], open[k]) = (self.mk_proj(s, i, of[k]), true),
                }
            }
            let [x, y] = of;
            let step = match (open, self.height(x), self.height(y)) {
                ([true, true], Some(h), Some(k)) => {
                    let key = pair_key(x, y);
                    if self.under_one_height(x, y) && !self.c.neq.contains(&key) {
                        if self.beside(|k| k.compare_wrappers(x, y))? == Out::Yes {
                            return Ok(Some([a, a]));
                        }
                        self.c.neq.insert(key);
                    }
                    [h >= k, k >= h]
                }
                ([true, false], Some(_), _) => [true, false],
                ([false, true], _, Some(_)) => [false, true],
                // both fields are read, or one of the structures is stuck
                _ => return Ok((read != [a, b]).then_some(read)),
            };
            for k in 0..2 {
                if step[k] {
                    let opened = self.unfold_blocking(of[k])?;
                    if opened == of[k] {
                        return Ok((read != [a, b]).then_some(read));
                    }
                    of[k] = opened
                }
            }
        }
    }
    /// A step has brought two terms to the same letters. Lean's kernel reduces a recursor at the head before it compares
    /// them, also below fields, and what the recursor takes apart is computed for that.
    pub(crate) fn look_met(&mut self, a: ExprId, b: ExprId) -> R<()> {
        if self.ex.look && a == b {
            let mut e = a;
            while let Node::Proj(_, _, x) = self.node(self.head(e)) {
                e = x
            }
            let e = self.whnf_core_fast(e, true)?;
            self.recursor_first(e)?;
        }
        Ok(())
    }
    /// Something that Lean's kernel does, too, but nobody has asked it when: a number that it refuses says nothing there,
    /// and the look ends (`Kernel::long`).
    #[inline]
    pub(crate) fn beside<T>(&mut self, f: impl FnOnce(&mut Self) -> R<T>) -> R<T> {
        let was = self.ex.unsure;
        self.ex.unsure |= self.ex.look;
        let r = f(self);
        self.ex.unsure = was;
        r
    }
    /// The words that an operation of a look reads and writes are steps, too. A number that is refused is not made.
    pub(crate) fn look_words(&mut self, op: Op, a: &Nat, b: &Nat) -> R<()> {
        if !self.ex.look {
            return Ok(());
        }
        let made = match (op, b.to_u64()) {
            (Op::Pow, Some(e)) => (a.limb_count() as u64).saturating_mul(e),
            (Op::ShiftLeft, Some(s)) => a.limb_count() as u64 + s / 64,
            _ => 0,
        };
        if made > crate::native::WORDS {
            return Ok(());
        }
        let (la, lb) = (a.limb_count() as u64, b.limb_count() as u64);
        let products = match op {
            Op::Mul if !a.one_word() && !b.one_word() => products(la.min(lb)) * (la.max(lb) / la.min(lb).max(1) + 1),
            Op::Pow if !a.power_of_two() => products(made / 2 + 1),
            Op::Div | Op::Mod => lb * (la.saturating_sub(lb) + 1),
            Op::Gcd => 3 * la * lb,
            _ => 0,
        };
        self.look_long(la + lb + made + products / 16)
    }
    /// So many words of numbers are read or made next.
    pub(crate) fn look_long(&mut self, words: u64) -> R<()> {
        if !self.ex.look {
            return Ok(());
        }
        self.steps += words / WORDS;
        // what is too long for this look is not computed, and not paid for
        if self.steps > self.max_steps {
            return decline("a look at numbers too long");
        }
        self.ex.spent.set(self.ex.spent.get() + 8 * words);
        Ok(())
    }
}
