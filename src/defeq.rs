//! Definitional equality.
use crate::env::{Hint, Kind, QuotKind};
use crate::heap::{Node, NONE};
use crate::kernel::*;
use crate::nat::Nat;
use crate::prelude::Op;
use std::cell::{Cell, RefCell};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Out {
    Yes,
    No,
    Exceeded,
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Budget {
    active: bool,
    limit: u64,
    spent: u64,
    learned: u64,
    depth: u32,
}

thread_local! {
    static BUDGET: Cell<Budget> = Cell::new(Budget {
        active: false,
        limit: 0,
        spent: 0,
        learned: 0,
        depth: 0,
    });
    /// Pairs currently being eta-expanded by rule 12 (partial application), to stop rule 9's head
    /// comparison from re-entering the same expansion for ever.
    static ACTIVE_ETA: RefCell<Vec<(ExprId, ExprId)>> = RefCell::new(Vec::new());
}

const INITIAL_BUDGET: u64 = 512;

#[derive(Clone, Copy)]
struct Block {
    name: NameId,
    levels: LevelsId,
    hint: Hint,
}

enum Wrap {
    App(ExprId),
    Proj(NameId, u32),
}

enum Step {
    A,
    B,
    Both,
}

fn op_arity(op: Op) -> usize {
    match op {
        Op::Succ | Op::BytesSize => 1,
        _ => 2,
    }
}

fn hint_rank(h: Hint) -> (u8, u32) {
    match h {
        Hint::Opaque => (0, 0),
        Hint::Regular(n) => (1, n),
        Hint::Abbrev => (2, 0),
    }
}

/// How the comparisons that stand have used their steps, and the pairs that eta has open.
#[cfg(audit)]
pub(crate) fn budget() -> (Budget, Vec<(ExprId, ExprId)>) {
    (BUDGET.with(|c| c.get()), ACTIVE_ETA.with(|v| v.borrow().clone()))
}
pub(crate) fn pair_key(a: ExprId, b: ExprId) -> (ExprId, ExprId) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

impl Kernel {
    pub fn clear_defeq_memos() {
        ACTIVE_ETA.with(|v| v.borrow_mut().clear());
    }
    /// How a comparison stands. What is given back puts it there again: a look (`look.rs`) leaves nothing behind, and the
    /// audit drops a question of its own wherever it is, and then nobody has undone what was begun.
    pub(crate) fn standing(&self) -> impl FnOnce(&mut Kernel) {
        let (budget, pairs) = (BUDGET.with(|c| c.get()), ACTIVE_ETA.with(|v| v.borrow().len()));
        let (quiet, in_order, clean) = (self.ex.quiet, self.ex.in_order, self.ex.clean);
        move |k| {
            BUDGET.with(|c| c.set(budget));
            ACTIVE_ETA.with(|v| v.borrow_mut().truncate(pairs));
            (k.ex.quiet, k.ex.in_order, k.ex.clean) = (quiet, in_order, clean)
        }
    }

    fn budget_tick() -> bool {
        BUDGET.with(|c| {
            let mut s = c.get();
            if !s.active {
                return false;
            }
            s.spent += 1;
            let over = s.spent > s.limit;
            c.set(s);
            over
        })
    }
    fn begin_arg_cmp() -> (bool, u64, u64) {
        BUDGET.with(|c| {
            let mut s = c.get();
            let saved = (s.active, s.limit, s.spent);
            // Nested argument comparisons share one budget: nesting counts as work.
            if !s.active {
                s.spent = 0;
            }
            s.active = true;
            s.limit = s.learned;
            c.set(s);
            saved
        })
    }
    fn end_arg_cmp(saved: (bool, u64, u64)) {
        BUDGET.with(|c| {
            let mut s = c.get();
            s.active = saved.0;
            s.limit = saved.1;
            s.spent = saved.2;
            c.set(s);
        });
    }
    fn raise_budget() {
        BUDGET.with(|c| {
            let mut s = c.get();
            s.learned = s.learned.saturating_add(INITIAL_BUDGET);
            s.limit = s.learned;
            c.set(s);
        });
    }

    /// Both sides are well typed (and have the same type, except where the caller compares types or two proofs).
    pub fn def_eq(&mut self, a: ExprId, b: ExprId) -> R<bool> {
        if self.ex.in_order || BUDGET.with(|c| c.get().depth) != 0 {
            return self.def_eq_once(a, b);
        }
        let (unknown, refused) = (self.ex.unknown, self.ex.refused);
        self.ex.clean = self.ex.refusals;
        let r = self.def_eq_once(a, b);
        if self.ex.refusals == self.ex.clean {
            return r;
        }
        // The first number that Lean's kernel refuses. Whether it gets there hangs on the order in which definitions are
        // opened, so the comparison ended there (`spoilt`), and it is asked again in Lean's order
        (self.ex.unknown, self.ex.refused) = (unknown, refused);
        self.c.clear();
        self.ex.in_order = true;
        let r = self.def_eq_once(a, b);
        self.ex.in_order = false;
        r
    }
    /// A number that Lean's kernel refuses was met: what is found from here on counts for nothing.
    fn spoilt(&self) -> bool {
        !self.ex.in_order && self.ex.refusals != self.ex.clean
    }
    fn def_eq_once(&mut self, a: ExprId, b: ExprId) -> R<bool> {
        // only for tests of the engine: it answers for the plain modules too
        #[cfg(engine_all)]
        if !self.en.judge {
            return self.conv(crate::clo::Cl { n: a, e: 0, k: 0 }, crate::clo::Cl { n: b, e: 0, k: 0 });
        }
        // A question of its own, also when reduction asks it in the middle of a comparison that has a budget: without
        // one. "Exceeded" would come back as "different", and the reduction would remember a term as stuck because time
        // ran out.
        let outer = BUDGET.with(|c| {
            let mut s = c.get();
            let outer = (s.active, s.limit, s.spent);
            s.active = false;
            s.limit = 0;
            s.spent = 0;
            if s.depth == 0 {
                s.learned = INITIAL_BUDGET
            }
            s.depth += 1;
            c.set(s);
            outer
        });
        let r = self.def_eq_core(a, b);
        BUDGET.with(|c| {
            let mut s = c.get();
            s.depth -= 1;
            (s.active, s.limit, s.spent) = outer;
            c.set(s);
        });
        match r? {
            Out::Yes => Ok(true),
            Out::No | Out::Exceeded => Ok(false),
        }
    }

    fn eq_find(&mut self, x: ExprId) -> ExprId {
        let mut r = x;
        loop {
            match self.c.eq_parent.get(&r).copied() {
                Some(p) if p != r => r = p,
                _ => break,
            }
        }
        let mut cur = x;
        while cur != r {
            match self.c.eq_parent.get(&cur).copied() {
                Some(p) if p != cur => {
                    self.c.eq_parent.insert(cur, r);
                    cur = p;
                }
                _ => break,
            }
        }
        r
    }
    fn eq_union(&mut self, a: ExprId, b: ExprId) {
        let ra = self.eq_find(a);
        let rb = self.eq_find(b);
        if ra != rb {
            if ra < rb {
                self.c.eq_parent.insert(rb, ra);
            } else {
                self.c.eq_parent.insert(ra, rb);
            }
        }
    }
    /// a and b were found equal before. In a look exactly this pair: Lean's kernel concludes nothing from two others.
    fn known_eq(&mut self, a: ExprId, b: ExprId) -> bool {
        if self.ex.look {
            return self.c.asked.contains(&pair_key(a, b));
        }
        self.eq_find(a) == self.eq_find(b)
    }
    fn yes(&mut self, a: ExprId, b: ExprId) -> Out {
        if self.ex.look {
            self.c.asked.insert(pair_key(a, b));
            return Out::Yes;
        }
        self.eq_union(a, b);
        Out::Yes
    }

    fn is_bool_true(&self, e: ExprId) -> bool {
        match self.node(e) {
            Node::Const(n, ls) => n == self.pre.bool_true && ls == 0,
            _ => false,
        }
    }

    fn pred(&mut self, e: ExprId) -> Option<ExprId> {
        match self.node(e) {
            Node::NatLit(i) => {
                if self.ex.natval(i).is_zero() {
                    None
                } else {
                    let m = self.ex.natval(i).sub(&Nat::from_u64(1));
                    Some(self.mk_nat(m))
                }
            }
            Node::App(f, x) => {
                if let Node::Const(n, ls) = self.node(f) {
                    if n == self.pre.nat_succ && ls == 0 && self.env.ctor(n).is_some() {
                        return Some(x);
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn blocking_def(&self, e: ExprId) -> Option<Block> {
        let mut cur = e;
        loop {
            match self.node(cur) {
                Node::App(f, _) => cur = f,
                Node::Proj(_, _, s) => cur = s,
                Node::Const(n, ls) => {
                    return match &self.env.get(n)?.kind {
                        Kind::Def { hint, .. } => Some(Block { name: n, levels: ls, hint: *hint }),
                        _ => None,
                    };
                }
                _ => return None,
            }
        }
    }

    fn wrappers(&self, e: ExprId) -> Option<Vec<Wrap>> {
        let mut out = Vec::new();
        let mut cur = e;
        loop {
            match self.node(cur) {
                Node::App(f, a) => {
                    out.push(Wrap::App(a));
                    cur = f;
                }
                Node::Proj(s, i, x) => {
                    out.push(Wrap::Proj(s, i));
                    cur = x;
                }
                Node::Const(..) => {
                    out.reverse();
                    return Some(out);
                }
                _ => return None,
            }
        }
    }

    pub(crate) fn compare_wrappers(&mut self, a: ExprId, b: ExprId) -> R<Out> {
        let Some(mut wa) = self.wrappers(a) else {
            return Ok(Out::No);
        };
        let Some(mut wb) = self.wrappers(b) else {
            return Ok(Out::No);
        };
        if wa.len() != wb.len() {
            return Ok(Out::No);
        }
        // Lean's kernel compares the last arguments first
        if self.ex.in_order {
            wa.reverse();
            wb.reverse();
        }
        for (x, y) in wa.iter().zip(wb.iter()) {
            match (x, y) {
                (Wrap::Proj(s1, i1), Wrap::Proj(s2, i2)) => {
                    if s1 != s2 || i1 != i2 {
                        return Ok(Out::No);
                    }
                }
                (Wrap::App(e1), Wrap::App(e2)) => match self.def_eq_core(*e1, *e2)? {
                    Out::Yes => {}
                    Out::No => return Ok(Out::No),
                    Out::Exceeded => return Ok(Out::Exceeded),
                },
                _ => return Ok(Out::No),
            }
        }
        Ok(Out::Yes)
    }

    /// Is the same recursor at the head of both?
    fn same_recursor(&self, a: ExprId, b: ExprId) -> bool {
        match (self.node(self.head(a)), self.node(self.head(b))) {
            (Node::Const(m, _), Node::Const(n, _)) => m == n && self.is_recursor(m),
            _ => false,
        }
    }
    fn is_recursor(&self, n: NameId) -> bool {
        matches!(
            self.env.get(n).map(|d| &d.kind),
            Some(Kind::Rec(_)) | Some(Kind::Quot(QuotKind::Lift)) | Some(Kind::Quot(QuotKind::Ind))
        )
    }
    /// A recursor at the head: Lean's kernel reduces what it takes apart before it looks at the other side. (The same
    /// recursor on both sides: the arguments are compared first here, but not when the question is asked in its order.)
    pub(crate) fn recursor_first(&mut self, e: ExprId) -> R<ExprId> {
        match self.node(self.head(e)) {
            Node::Const(n, _) if self.is_recursor(n) => self.whnf_core_fast(e, false),
            _ => Ok(e),
        }
    }
    /// `compare_wrappers` where Lean's kernel opens the two before it looks at the arguments. With a number in them that it
    /// refuses the comparison says nothing: all goes on in the order of Lean's kernel.
    fn tried_wrappers(&mut self, a: ExprId, b: ExprId) -> R<Out> {
        if let Some(r) = self.quietly(|k| k.compare_wrappers(a, b))? {
            return Ok(r);
        }
        // the same field of two terms: here Lean's kernel compares the two terms first
        match self.same_field(a, b) {
            Some((x, y)) => self.def_eq_core(x, y),
            None => Ok(Out::No),
        }
    }
    pub(crate) fn same_field(&self, a: ExprId, b: ExprId) -> Option<(ExprId, ExprId)> {
        match (self.node(a), self.node(b)) {
            (Node::Proj(s, i, x), Node::Proj(t, j, y)) if s == t && i == j => Some((x, y)),
            _ => None,
        }
    }
    pub(crate) fn unfold_blocking(&mut self, e: ExprId) -> R<ExprId> {
        let h = self.head(e);
        match self.node(h) {
            Node::Const(..) => match self.unfold(e)? {
                Some(v) => Ok(v),
                None => Ok(e),
            },
            Node::Proj(..) => self.step_proj_chain(e),
            _ => Ok(e),
        }
    }

    fn step_proj_chain(&mut self, e: ExprId) -> R<ExprId> {
        self.guard()?;
        match self.node(e) {
            Node::App(f, a) => {
                let f2 = self.step_proj_chain(f)?;
                Ok(self.mk_app(f2, a))
            }
            Node::Proj(s, i, x) => {
                let x2 = self.step_proj_chain(x)?;
                Ok(self.mk_proj(s, i, x2))
            }
            Node::Const(..) => match self.unfold(e)? {
                Some(v) => Ok(v),
                None => Ok(e),
            },
            _ => Ok(e),
        }
    }

    fn defeq_is_nat_value(&self, e: ExprId) -> bool {
        match self.node(e) {
            Node::NatLit(_) => true,
            Node::Const(n, ls) => n == self.pre.nat_zero && ls == 0,
            _ => false,
        }
    }

    fn defeq_native_stuck(&mut self, e: ExprId) -> R<bool> {
        let h = self.head(e);
        let Node::Const(n, _) = self.node(h) else {
            return Ok(false);
        };
        let Some(&op) = self.pre.ops.get(&n) else {
            return Ok(false);
        };
        if matches!(op, Op::BytesSize | Op::BytesGet) {
            return Ok(false);
        }
        let (_, args) = self.spine(e);
        if args.len() != op_arity(op) {
            return Ok(false);
        }
        for &x in &args {
            let x = self.whnf(x)?;
            if !self.defeq_is_nat_value(x) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// whnf_core, skipping the cases where it is certain to return the term unchanged (avoids spine + rebuild
    /// for constructor- and definition-headed applications, which is most of the work in long chains).
    pub fn whnf_core_fast(&mut self, e: ExprId, cheap: bool) -> R<ExprId> {
        match self.node(e) {
            Node::Sort(_)
            | Node::Pi(..)
            | Node::Lam(..)
            | Node::NatLit(_)
            | Node::StrLit(_)
            | Node::BytesLit(_)
            | Node::Const(..)
            | Node::BVar(_) => Ok(e),
            Node::App(..) => {
                let h = self.head(e);
                match self.node(h) {
                    Node::Const(n, _) => {
                        let is_rc = matches!(
                            self.env.get(n).map(|d| &d.kind),
                            Some(Kind::Rec(_)) | Some(Kind::Quot(QuotKind::Lift)) | Some(Kind::Quot(QuotKind::Ind))
                        );
                        if is_rc {
                            self.whnf_core(e, cheap)
                        } else {
                            Ok(e)
                        }
                    }
                    Node::FVar(_, _, val) if val != NONE => self.whnf_core(e, cheap),
                    Node::FVar(..) => Ok(e),
                    _ => self.whnf_core(e, cheap),
                }
            }
            _ => self.whnf_core(e, cheap),
        }
    }

    /// Two closed sides, where an operation is at the head of one: Lean's kernel computes both and goes on with the
    /// numbers, whatever the arguments are. What the sides are then, and whether there was an operation.
    fn compute_closed(&mut self, a: ExprId, b: ExprId) -> R<([ExprId; 2], bool)> {
        let (mut sides, mut any) = ([a, b], false);
        if self.ex.has_fvar(a) || self.ex.has_fvar(b) {
            return Ok((sides, any));
        }
        for x in &mut sides {
            if let Node::Const(n, _) = self.node(self.head(*x)) {
                if self.pre.ops.contains_key(&n) {
                    *x = self.reduce_native(*x)?.unwrap_or(*x);
                    any = true;
                }
            }
        }
        Ok((sides, any))
    }
    /// Whether Lean's kernel compares the arguments of two such terms before it opens them: a definition with a height
    /// stands at the head, and no field of it, and it has arguments.
    fn arguments_first(&self, a: ExprId, hint: Hint) -> bool {
        matches!(hint, Hint::Regular(_))
            && matches!(self.node(a), Node::App(..))
            && matches!(self.node(self.head(a)), Node::Const(..))
    }
    /// The rank of the definition that is opened next in e.
    pub(crate) fn height(&self, e: ExprId) -> Option<(u8, u32)> {
        self.blocking_def(e).map(|d| self.field_first(e, hint_rank(d.hint)))
    }
    /// The same definition with a height stands at the head of both, with the same levels and with arguments.
    pub(crate) fn under_one_height(&mut self, a: ExprId, b: ExprId) -> bool {
        match (self.blocking_def(a), self.blocking_def(b)) {
            (Some(x), Some(y)) if x.name == y.name => {
                (x.levels == y.levels || self.lv.eq_lists(x.levels, y.levels)) && self.arguments_first(a, x.hint) && self.arguments_first(b, y.hint)
            }
            _ => false,
        }
    }
    /// The rank of a term that is opened next: a field of an instance comes before every definition.
    fn field_first(&self, a: ExprId, rank: (u8, u32)) -> (u8, u32) {
        if matches!(self.node(self.head(a)), Node::Proj(..)) {
            (3, 0)
        } else {
            rank
        }
    }
    /// Two applications of one abbreviation with equal arguments are equal, and here that is enough. Lean's kernel
    /// compares arguments first only below a definition with a height: it opens these two, and what it finds then may be
    /// a number that it refuses. Such steps are done until an operation is computed or arguments come first: those of a
    /// definition that such a step has brought there nobody has compared, so they are.
    fn follow_abbrevs(&mut self, mut a: ExprId, mut b: ExprId) -> R<()> {
        let mut known = true;
        while !self.ex.has_fvar(a) && !self.ex.has_fvar(b) {
            self.guard()?;
            // common successors go first, and the terms before the same field of them
            let peeled = match (self.pred(a), self.pred(b)) {
                (Some(p), Some(q)) => Some((p, q)),
                _ => self.same_field(a, b),
            };
            if let Some((p, q)) = peeled {
                if p == q {
                    return Ok(());
                }
                // what costs nothing is done before anything is computed
                (a, b) = (self.whnf_core_fast(p, true)?, self.whnf_core_fast(q, true)?);
                if a == b {
                    return Ok(());
                }
                known &= a == p && b == q;
                continue;
            }
            // what a recursor takes apart is reduced before anything is computed, too
            let (c, d) = (self.recursor_first(a)?, self.recursor_first(b)?);
            if c != a || d != b {
                if c == d {
                    return Ok(());
                }
                (a, b, known) = (c, d, false);
                continue;
            }
            if self.compute_closed(a, b)?.1 {
                return Ok(());
            }
            let (Some(x), Some(y)) = (self.blocking_def(a), self.blocking_def(b)) else {
                // what a step has brought in is compared as Lean's kernel goes on to compare it: the fields are read
                // first, then all is asked. That it is equal is known, and a number that it refuses says so by itself
                if known {
                    return Ok(());
                }
                let (c, d) = (self.whnf_core_fast(a, false)?, self.whnf_core_fast(b, false)?);
                if c != d && (c != a || d != b) {
                    (a, b) = (c, d);
                    continue;
                }
                if c != d {
                    self.def_eq_core(a, b)?;
                }
                return Ok(());
            };
            let (h, k) = (self.field_first(a, hint_rank(x.hint)), self.field_first(b, hint_rank(y.hint)));
            if x.name == y.name && self.arguments_first(a, x.hint) {
                if known {
                    return Ok(());
                }
                if self.lv.eq_lists(x.levels, y.levels) {
                    let saved = Self::begin_arg_cmp();
                    let r = self.compare_wrappers(a, b);
                    Self::end_arg_cmp(saved);
                    match r? {
                        Out::Yes => return Ok(()),
                        Out::No => {}
                        Out::Exceeded => Self::raise_budget(),
                    }
                }
            }
            known = false;
            let (c, d) = (a, b);
            if h >= k {
                let u = self.unfold_blocking(a)?;
                a = self.whnf_core_fast(u, true)?;
            }
            if k >= h {
                let u = self.unfold_blocking(b)?;
                b = self.whnf_core_fast(u, true)?;
            }
            if a == b || a == c && b == d {
                return Ok(());
            }
        }
        Ok(())
    }

    fn step_side(&mut self, e: ExprId) -> R<(ExprId, bool)> {
        if let Some(&r) = self.c.step.get(&e) {
            return Ok((r, r != e));
        }
        let r = self.step_side_go(e)?;
        self.c.step.insert(e, r.0);
        Ok(r)
    }

    fn step_side_go(&mut self, e: ExprId) -> R<(ExprId, bool)> {
        let h = self.head(e);
        let is_op = match self.node(h) {
            Node::Const(n, _) => self.pre.ops.contains_key(&n),
            _ => false,
        };
        if is_op {
            // On an open term, try the native operation only when every argument is a numeral, a
            // let-bound variable or a free variable (cheap to bring to whnf); otherwise unfolding has
            // the first chance.
            let cheap = !self.ex.open_fvar(e) || self.far_pow(e)?;
            if cheap {
                // where Lean's kernel computes it, that was done before (`compute_closed`)
                match self.quietly(|k| Ok((k.reduce_native(e)?, k.defeq_native_stuck(e)?)))? {
                    Some((Some(r), _)) => return Ok((self.whnf_core_fast(r, true)?, true)),
                    Some((None, true)) => return Ok((e, false)),
                    Some((None, false)) => {}
                    // With a variable on the other side Lean's kernel does not compute it either, but opens it: `t / 0` and
                    // `t * 0` do not need t. It may find what we do not
                    None => {
                        self.ex.unknown |= !self.ex.refused;
                        if self.ex.refused {
                            return Ok((e, false));
                        }
                        // its own two numbers may be the ones refused: opened, it would count down from the second
                        if self.quietly(|k| k.defeq_native_stuck(e))? == Some(true) {
                            return match self.pow_step(e)? {
                                Some(r) => Ok((r, true)),
                                None => Ok((e, false)),
                            };
                        }
                    }
                }
            }
        } else if !self.ex.has_fvar(e) && !self.ex.look {
            // A closed term whose head is not a native operation: compute its weak head normal form.
            if let Some(w) = self.quietly(|k| k.whnf(e))? {
                if w != e {
                    return Ok((w, true));
                }
            }
        }
        let u = self.unfold_blocking(e)?;
        let w = self.whnf_core_fast(u, true)?;
        Ok((w, true))
    }

    /// `Nat.pow m n` with an n so big that no number but 0 and 1 has such a power (`WORDS`). The definition would count down
    /// from it, so the operation is tried first even if m is an open term: it may come to a number.
    fn far_pow(&mut self, e: ExprId) -> R<bool> {
        let Node::App(f, x) = self.node(e) else { return Ok(false) };
        let Node::App(h, _) = self.node(f) else { return Ok(false) };
        let Node::Const(n, _) = self.node(h) else { return Ok(false) };
        if self.pre.ops.get(&n) != Some(&Op::Pow) || self.ex.has_fvar(x) {
            return Ok(false);
        }
        Ok(self.quietly(|k| k.whnf(x))?.and_then(|x| self.nat_value(x)).is_some_and(|x| x.bits() > 24))
    }

    /// `Nat.pow m n` with a number for n that is not 0: `Nat.mul (Nat.pow m (n - 1)) m`, the equation that `check_pow`
    /// verified. Lean's kernel gets there by the definition, and what it finds has other letters than `Nat.pow m (n - 1)`:
    /// beside that very term it computes both, and refuses. So m stands below a beta step in the smaller power.
    fn pow_step(&mut self, e: ExprId) -> R<Option<ExprId>> {
        let (h, args) = self.spine(e);
        let Node::Const(n, _) = self.node(h) else { return Ok(None) };
        if self.pre.ops.get(&n) != Some(&Op::Pow) || args.len() != 2 {
            return Ok(None);
        }
        let x = self.whnf(args[1])?;
        let Some(x) = self.nat_value(x).filter(|x| !x.is_zero()) else { return Ok(None) };
        let x = self.mk_nat(x.sub(&Nat::from_u64(1)));
        let mul = self.mk_const(self.pre.nat_mul, 0);
        let nat = self.mk_const(self.pre.nat, 0);
        let v = self.mk_bvar(0);
        let id = self.mk_lam(nat, v);
        let base = self.mk_app(id, args[0]);
        let p = self.mk_app(h, base);
        let p = self.mk_app(p, x);
        let m = self.mk_app(mul, p);
        Ok(Some(self.mk_app(m, args[0])))
    }

    fn rule2(&mut self, a: ExprId, b: ExprId) -> R<Option<Out>> {
        match (self.node(a), self.node(b)) {
            (Node::Sort(la), Node::Sort(lb)) => Ok(Some(if self.lv.eq(la, lb) { Out::Yes } else { Out::No })),
            (Node::Lam(da, ba), Node::Lam(db, bb)) => Ok(Some(self.cmp_binder(da, ba, db, bb)?)),
            (Node::Pi(da, ba), Node::Pi(db, bb)) => Ok(Some(self.cmp_binder(da, ba, db, bb)?)),
            // by value: a node of the engine and one of the file can hold the same literal
            (Node::NatLit(_), Node::NatLit(_)) => {
                Ok(Some(if a == b || self.ex.natval(a) == self.ex.natval(b) { Out::Yes } else { Out::No }))
            }
            (Node::StrLit(x), Node::StrLit(y)) => {
                Ok(Some(if x == y || self.ex.strs[x as usize] == self.ex.strs[y as usize] {
                    Out::Yes
                } else {
                    Out::No
                }))
            }
            (Node::BytesLit(x), Node::BytesLit(y)) => {
                Ok(Some(if x == y || self.ex.bytes[x as usize] == self.ex.bytes[y as usize] {
                    Out::Yes
                } else {
                    Out::No
                }))
            }
            _ => Ok(None),
        }
    }

    fn cmp_binder(&mut self, da: ExprId, ba: ExprId, db: ExprId, bb: ExprId) -> R<Out> {
        match self.def_eq_core(da, db)? {
            Out::Yes => {}
            r => return Ok(r),
        }
        let x = self.open(da);
        let ba2 = self.instantiate(ba, x);
        let bb2 = self.instantiate(bb, x);
        let r = self.def_eq_core(ba2, bb2);
        self.close(1);
        r
    }

    fn full_ctor_app(&self, e: ExprId) -> Option<(NameId, u32, u32, Vec<ExprId>)> {
        let (h, args) = self.spine(e);
        let Node::Const(cn, _) = self.node(h) else {
            return None;
        };
        let c = self.env.ctor(cn)?;
        let ind = self.env.induct(c.induct)?;
        if !ind.flags.has_eta {
            return None;
        }
        if args.len() != (c.num_params + c.num_fields) as usize {
            return None;
        }
        Some((c.induct, c.num_params, c.num_fields, args))
    }

    fn induct_has_eta(&mut self, ty: ExprId) -> R<bool> {
        let t = self.whnf(ty)?;
        let (h, args) = self.spine(t);
        let Node::Const(n, _) = self.node(h) else {
            return Ok(false);
        };
        let Some(ind) = self.env.induct(n) else {
            return Ok(false);
        };
        Ok(ind.flags.has_eta && args.len() == ind.num_params as usize)
    }

    /// Compare under all the missing binders of a partial K or structure
    /// recursor, including its major. The one-binder case stays in partial_side.
    /// Reuse reduce_rec so a neutral major with incompatible indices stays stuck.
    fn partial_rec(&mut self, x: ExprId, mut y: ExprId, flip: bool) -> R<Out> {
        let head = self.head(x);
        let Node::Const(name, _) = self.node(head) else { return Ok(Out::No) };
        let Some(rec) = self.env.rec(name) else { return Ok(Out::No) };
        let major = rec.major_idx();
        if crate::heap::nargs(x) >= major || rec.rules.is_empty()
            || !(rec.k || self.env.induct(rec.major).is_some_and(|i| i.flags.has_eta))
        {
            return Ok(Out::No);
        }
        let (_, mut args) = self.spine(x);
        let mut tx = self.infer(x, false)?;
        let mut ty = self.infer(y, false)?;
        let mut opened = 0;
        let out = (|| {
            while args.len() <= major {
                self.guard()?;
                if self.spoilt() || Self::budget_tick() {
                    return Ok(Out::Exceeded);
                }
                tx = self.whnf(tx)?;
                ty = self.whnf(ty)?;
                let (Node::Pi(d, u), Node::Pi(e, v)) = (self.node(tx), self.node(ty)) else {
                    return Ok(Out::No);
                };
                if d != e {
                    let same = self.def_eq_core(d, e)?;
                    if same != Out::Yes {
                        return Ok(same);
                    }
                }
                let c = self.open(d);
                opened += 1;
                args.push(c);
                y = self.mk_app(y, c);
                if args.len() <= major {
                    tx = self.instantiate(u, c);
                    ty = self.instantiate(v, c);
                }
            }
            let Some((rhs, vs)) = self.reduce_rec(head, &args, false)? else {
                return Ok(Out::No);
            };
            let w = self.mk_apps(rhs, &vs);
            if flip { self.def_eq_core(y, w) } else { self.def_eq_core(w, y) }
        })();
        self.close(opened);
        out
    }

    fn partial_side(&mut self, e: ExprId) -> R<Option<ExprId>> {
        let (h, args) = self.spine(e);
        let Node::Const(n, _) = self.node(h) else {
            return Ok(None);
        };
        let mut is_ctor = false;
        if let Some(c) = self.env.ctor(n) {
            if let Some(ind) = self.env.induct(c.induct) {
                if ind.flags.has_eta && (args.len() as u32) < c.num_params + c.num_fields {
                    is_ctor = true;
                }
            }
        }
        let mut is_rec = false;
        let mut rec_k = false;
        if let Some(rec) = self.env.rec(n) {
            if args.len() == rec.major_idx() {
                is_rec = true;
                rec_k = rec.k;
            }
        }
        if !is_ctor && !is_rec {
            return Ok(None);
        }
        let ty = self.infer(e, false)?;
        let ty = self.whnf(ty)?;
        let Node::Pi(dom, _) = self.node(ty) else {
            return Ok(None);
        };
        if is_rec && !is_ctor && !rec_k {
            if !self.induct_has_eta(dom)? {
                return Ok(None);
            }
        }
        Ok(Some(dom))
    }

    /// Any two terms of type `ty` are equal: see KERNEL.md, "Unit-like types".
    pub fn unit_like(&mut self, ty: ExprId) -> R<bool> {
        self.guard()?;
        if let Some(&r) = self.c.unit_like.get(&ty) {
            return Ok(r);
        }
        let t = self.whnf(ty)?;
        if t != ty {
            if let Some(&r) = self.c.unit_like.get(&t) {
                self.c.unit_like.insert(ty, r);
                return Ok(r);
            }
        }
        let r = self.unit_like_whnf(t)?;
        self.c.unit_like.insert(ty, r);
        if t != ty {
            self.c.unit_like.insert(t, r);
        }
        Ok(r)
    }

    fn unit_like_whnf(&mut self, t: ExprId) -> R<bool> {
        match self.node(t) {
            Node::Pi(dom, cod) => {
                let x = self.open(dom);
                let c = self.instantiate(cod, x);
                let r = self.unit_like(c);
                self.close(1);
                r
            }
            Node::Const(..) | Node::App(..) => {
                let (h, args) = self.spine(t);
                let Node::Const(s, _) = self.node(h) else {
                    return Ok(false);
                };
                let (has_eta, num_params, ctor) = match self.env.induct(s) {
                    Some(ind) => (ind.flags.has_eta, ind.num_params, ind.ctors.first().copied()),
                    None => return Ok(false),
                };
                if !has_eta || args.len() != num_params as usize {
                    return Ok(false);
                }
                let Some(cname) = ctor else {
                    return Ok(false);
                };
                let (num_fields, cty) = match (self.env.ctor(cname), self.env.get(cname)) {
                    (Some(c), Some(d)) => (c.num_fields, d.ty),
                    _ => return Ok(false),
                };
                let mut t = cty;
                for &p in &args {
                    match self.node(t) {
                        Node::Pi(_, body) => {
                            t = self.instantiate(body, p);
                        }
                        _ => return Ok(false),
                    }
                }
                let mut opened = 0u32;
                let mut res: R<bool> = Ok(true);
                for _ in 0..num_fields {
                    let Node::Pi(field_ty, rest) = self.node(t) else {
                        res = Ok(false);
                        break;
                    };
                    let ok = match self.is_prop(field_ty) {
                        Ok(true) => Ok(true),
                        Ok(false) => self.unit_like(field_ty),
                        Err(e) => Err(e),
                    };
                    match ok {
                        Ok(true) => {}
                        Ok(false) => {
                            res = Ok(false);
                            break;
                        }
                        Err(e) => {
                            res = Err(e);
                            break;
                        }
                    }
                    let x = self.open(field_ty);
                    opened += 1;
                    t = self.instantiate(rest, x);
                }
                self.close(opened);
                res
            }
            _ => Ok(false),
        }
    }

    pub(crate) fn def_eq_core(&mut self, a0: ExprId, b0: ExprId) -> R<Out> {
        let mut a = a0;
        let mut b = b0;
        'restart: loop {
            self.guard()?;
            if self.spoilt() || Self::budget_tick() {
                return Ok(Out::Exceeded);
            }
            // 1
            if a == b || self.known_eq(a, b) {
                return Ok(Out::Yes);
            }
            // 2
            if let Some(r) = self.rule2(a, b)? {
                return Ok(if r == Out::Yes { self.yes(a, b) } else { r });
            }
            // 3
            if self.is_bool_true(b) && !self.ex.has_fvar(a) {
                let wa = self.whnf(a)?;
                if wa == b {
                    return Ok(self.yes(a, b));
                }
            }
            // 4
            let ta = self.beside(|k| k.infer(a, false))?;
            if self.beside(|k| k.is_prop(ta))? {
                let tb = self.beside(|k| k.infer(b, false))?;
                // it reads the types of the proofs as they stand, before it reduces them, and compares them here
                let r = self.def_eq_core(ta, tb)?;
                return Ok(if r == Out::Yes { self.yes(a, b) } else { r });
            }
            // 5
            let a2 = self.whnf_core_fast(a, true)?;
            let b2 = self.whnf_core_fast(b, true)?;
            if a2 != a || b2 != b {
                a = a2;
                b = b2;
                self.look_met(a, b)?;
                if a == b || self.known_eq(a, b) {
                    return Ok(self.yes(a, b));
                }
                if let Some(r) = self.rule2(a, b)? {
                    return Ok(if r == Out::Yes { self.yes(a, b) } else { r });
                }
            }
            // 6
            loop {
                self.guard()?;
                if self.spoilt() || Self::budget_tick() {
                    return Ok(Out::Exceeded);
                }
                // 6a
                if let (Some(pa), Some(pb)) = (self.pred(a), self.pred(b)) {
                    let r = self.def_eq_core(pa, pb)?;
                    return Ok(if r == Out::Yes { self.yes(a, b) } else { r });
                }
                if self.ex.in_order || !self.same_recursor(a, b) {
                    let (c, d) = (self.recursor_first(a)?, self.recursor_first(b)?);
                    // the first pass asks only whether a number is refused there, and goes on with the two terms as they
                    // are: reduced alone, a recursor over a long number runs past the place where the two sides meet
                    if self.spoilt() {
                        continue;
                    }
                    if self.ex.in_order && (c != a || d != b) {
                        (a, b) = (c, d);
                        if a == b || self.known_eq(a, b) {
                            return Ok(self.yes(a, b));
                        }
                        if let Some(r) = self.rule2(a, b)? {
                            return Ok(if r == Out::Yes { self.yes(a, b) } else { r });
                        }
                        continue;
                    }
                }
                // in a look, for the first pass has tried all arguments before
                if self.ex.look {
                    if let Some([c, d]) = self.look_field(a, b)? {
                        if c == d || self.known_eq(c, d) {
                            return Ok(self.yes(a, b));
                        }
                        (a, b) = (c, d);
                        continue 'restart;
                    }
                }
                // Lean's kernel computes two closed sides, where an operation is at the head, before it looks at anything
                // else; a number that it refuses is noted
                let ([c, d], _) = self.compute_closed(a, b)?;
                if c != a || d != b {
                    (a, b) = (c, d);
                    if a == b || self.known_eq(a, b) {
                        return Ok(self.yes(a, b));
                    }
                    if let Some(r) = self.rule2(a, b)? {
                        return Ok(if r == Out::Yes { self.yes(a, b) } else { r });
                    }
                    continue;
                }
                let ba = self.blocking_def(a);
                let bb = self.blocking_def(b);
                if ba.is_none() && bb.is_none() {
                    // Neither side has a definition to unfold. If both are applications of the same constant
                    // (a recursor, a constructor, a theorem...), compare the arguments first: a recursor whose
                    // major is a constructor would otherwise be unfolded by rule 8 before its arguments are seen.
                    if let (Node::Const(na, la), Node::Const(nb, lb)) =
                        (self.node(self.head(a)), self.node(self.head(b)))
                    {
                        if na == nb && self.is_recursor(na) && (la == lb || self.lv.eq_lists(la, lb)) {
                            let key = pair_key(a, b);
                            if !self.c.neq.contains(&key) {
                                let saved = Self::begin_arg_cmp();
                                let r = self.tried_wrappers(a, b);
                                Self::end_arg_cmp(saved);
                                match r? {
                                    Out::Yes => {
                                        // Lean's kernel reduces the majors first
                                        self.whnf_core_fast(a, false)?;
                                        self.whnf_core_fast(b, false)?;
                                        return Ok(self.yes(a, b));
                                    }
                                    Out::No => {
                                        self.c.neq.insert(key);
                                    }
                                    Out::Exceeded => {
                                        Self::raise_budget();
                                        self.c.neq.insert(key);
                                    }
                                }
                            }
                        }
                    }
                    break;
                }
                let step = match (ba, bb) {
                    (Some(_), None) => Step::A,
                    (None, Some(_)) => Step::B,
                    (Some(x), Some(y)) => {
                        if x.name == y.name && (x.levels == y.levels || self.lv.eq_lists(x.levels, y.levels)) {
                            let key = pair_key(a, b);
                            let first = self.arguments_first(a, x.hint);
                            // Lean's kernel opens two abbreviations before it looks at their arguments
                            if !self.c.neq.contains(&key) && (first || !self.ex.look) {
                                let saved = Self::begin_arg_cmp();
                                let r = if first {
                                    self.compare_wrappers(a, b)
                                } else {
                                    self.tried_wrappers(a, b)
                                };
                                Self::end_arg_cmp(saved);
                                match r? {
                                    Out::Yes => {
                                        if !first {
                                            self.follow_abbrevs(a, b)?;
                                        }
                                        return Ok(self.yes(a, b));
                                    }
                                    Out::No => {
                                        self.c.neq.insert(key);
                                        Step::Both
                                    }
                                    Out::Exceeded => {
                                        Self::raise_budget();
                                        self.c.neq.insert(key);
                                        Step::Both
                                    }
                                }
                            } else {
                                Step::Both
                            }
                        } else {
                            let (mut ha, mut hb) = (hint_rank(x.hint), hint_rank(y.hint));
                            if self.ex.in_order {
                                (ha, hb) = (self.field_first(a, ha), self.field_first(b, hb));
                            }
                            if ha > hb {
                                Step::A
                            } else if hb > ha {
                                Step::B
                            } else {
                                Step::Both
                            }
                        }
                    }
                    (None, None) => unreachable!(),
                };
                let did_step;
                match step {
                    Step::A => {
                        let (na, s) = self.step_side(a)?;
                        a = na;
                        did_step = s;
                    }
                    Step::B => {
                        let (nb, s) = self.step_side(b)?;
                        b = nb;
                        did_step = s;
                    }
                    Step::Both => {
                        let (na, sa) = self.step_side(a)?;
                        let (nb, sb) = self.step_side(b)?;
                        a = na;
                        b = nb;
                        did_step = sa || sb;
                    }
                }
                if !did_step {
                    break;
                }
                // 6f
                self.look_met(a, b)?;
                if a == b || self.known_eq(a, b) {
                    return Ok(self.yes(a, b));
                }
                if let Some(r) = self.rule2(a, b)? {
                    return Ok(if r == Out::Yes { self.yes(a, b) } else { r });
                }
            }
            // 7
            match (self.node(a), self.node(b)) {
                (Node::Const(na, la), Node::Const(nb, lb)) => {
                    if na == nb && (la == lb || self.lv.eq_lists(la, lb)) {
                        return Ok(self.yes(a, b));
                    }
                }
                // the engine numbers variables by type and count: one number under two types is two variables
                (Node::FVar(ia, ta, _), Node::FVar(ib, tb, _)) => {
                    if ia == ib && ta == tb {
                        return Ok(self.yes(a, b));
                    }
                }
                (Node::Proj(sa, ia, xa), Node::Proj(sb, ib, xb)) => {
                    if sa == sb && ia == ib {
                        match self.def_eq_core(xa, xb)? {
                            Out::Yes => return Ok(self.yes(a, b)),
                            Out::No => {}
                            Out::Exceeded => return Ok(Out::Exceeded),
                        }
                    }
                }
                _ => {}
            }
            // 8
            let a8 = self.whnf_core_fast(a, false)?;
            let b8 = self.whnf_core_fast(b, false)?;
            if a8 != a || b8 != b {
                a = a8;
                b = b8;
                continue 'restart;
            }
            // 9
            if let (Node::App(fa, xa), Node::App(fb, xb)) = (self.node(a), self.node(b)) {
                if !matches!(self.node(fa), Node::App(..)) && !matches!(self.node(fb), Node::App(..)) {
                    let hkey = pair_key(fa, fb);
                    let active = ACTIVE_ETA.with(|v| v.borrow().contains(&hkey));
                    if !active {
                        match self.def_eq_core(fa, fb)? {
                            Out::Yes => match self.def_eq_core(xa, xb)? {
                                Out::Yes => return Ok(self.yes(a, b)),
                                Out::No => {}
                                Out::Exceeded => return Ok(Out::Exceeded),
                            },
                            Out::No => {}
                            Out::Exceeded => return Ok(Out::Exceeded),
                        }
                    }
                } else {
                    let (ha, aa) = self.spine(a);
                    let (hb, ab) = self.spine(b);
                    if aa.len() == ab.len() {
                        let hkey = pair_key(ha, hb);
                        let active = ACTIVE_ETA.with(|v| v.borrow().contains(&hkey));
                        if !active {
                            match self.def_eq_core(ha, hb)? {
                                Out::Yes => {
                                    let mut ok = true;
                                    for (x, y) in aa.iter().zip(ab.iter()) {
                                        match self.def_eq_core(*x, *y)? {
                                            Out::Yes => {}
                                            Out::No => {
                                                ok = false;
                                                break;
                                            }
                                            Out::Exceeded => return Ok(Out::Exceeded),
                                        }
                                    }
                                    if ok {
                                        return Ok(self.yes(a, b));
                                    }
                                }
                                Out::No => {}
                                Out::Exceeded => return Ok(Out::Exceeded),
                            }
                        }
                    }
                }
            }
            // 10 to 14
            return self.beside(|k| k.last_rules(a, b));
        }
    }
    /// What is asked when all else has said no. Where Lean's kernel asks it was never found out: `beside`.
    fn last_rules(&mut self, a: ExprId, b: ExprId) -> R<Out> {
        // 10
        let a_lam = matches!(self.node(a), Node::Lam(..));
        let b_lam = matches!(self.node(b), Node::Lam(..));
        if a_lam != b_lam {
            let (lam_side, other) = if a_lam { (a, b) } else { (b, a) };
            let ty = self.infer(other, false)?;
            let ty = self.whnf(ty)?;
            if let Node::Pi(dom, _) = self.node(ty) {
                let x = self.open(dom);
                let ox = self.mk_app(other, x);
                let body = self.abstract_fvars(ox, &[x]);
                self.close(1);
                let eta = self.mk_lam(dom, body);
                match self.def_eq_core(lam_side, eta)? {
                    Out::Yes => return Ok(self.yes(a, b)),
                    Out::No => {}
                    Out::Exceeded => return Ok(Out::Exceeded),
                }
            }
        }
        // 11
        if let Some((s, np, nf, args)) = self.full_ctor_app(a) {
            let ta = self.infer(a, false)?;
            let tb = self.infer(b, false)?;
            match self.def_eq_core(ta, tb)? {
                Out::Yes => {
                    let mut ok = true;
                    for i in 0..nf {
                        let field = args[(np + i) as usize];
                        let proj = self.mk_proj(s, i, b);
                        match self.def_eq_core(field, proj)? {
                            Out::Yes => {}
                            Out::No => {
                                ok = false;
                                break;
                            }
                            Out::Exceeded => return Ok(Out::Exceeded),
                        }
                    }
                    if ok {
                        return Ok(self.yes(a, b));
                    }
                }
                Out::No => {}
                Out::Exceeded => return Ok(Out::Exceeded),
            }
        } else if let Some((s, np, nf, args)) = self.full_ctor_app(b) {
            let ta = self.infer(a, false)?;
            let tb = self.infer(b, false)?;
            match self.def_eq_core(ta, tb)? {
                Out::Yes => {
                    let mut ok = true;
                    for i in 0..nf {
                        let field = args[(np + i) as usize];
                        let proj = self.mk_proj(s, i, a);
                        match self.def_eq_core(field, proj)? {
                            Out::Yes => {}
                            Out::No => {
                                ok = false;
                                break;
                            }
                            Out::Exceeded => return Ok(Out::Exceeded),
                        }
                    }
                    if ok {
                        return Ok(self.yes(a, b));
                    }
                }
                Out::No => {}
                Out::Exceeded => return Ok(Out::Exceeded),
            }
        }
        // 12
        let ps = match self.partial_side(a)? {
            Some(d) => Some((d, b)),
            None => match self.partial_side(b)? {
                Some(d) => Some((d, a)),
                None => None,
            },
        };
        if let Some((dom, other)) = ps {
            let oty = self.infer(other, false)?;
            let oty = self.whnf(oty)?;
            let same_dom = match self.node(oty) {
                Node::Pi(odom, _) => {
                    if dom == odom {
                        Out::Yes
                    } else {
                        self.def_eq_core(dom, odom)?
                    }
                }
                _ => Out::No,
            };
            if same_dom == Out::Exceeded {
                return Ok(Out::Exceeded);
            }
            if same_dom == Out::Yes {
                let x = self.open(dom);
                let ax = self.mk_app(a, x);
                let bx = self.mk_app(b, x);
                let key = pair_key(a, b);
                ACTIVE_ETA.with(|v| v.borrow_mut().push(key));
                let r = self.def_eq_core(ax, bx);
                ACTIVE_ETA.with(|v| v.borrow_mut().pop());
                self.close(1);
                match r? {
                    Out::Yes => return Ok(self.yes(a, b)),
                    Out::No => {}
                    Out::Exceeded => return Ok(Out::Exceeded),
                }
            }
        }
        for (x, y) in [(a, b), (b, a)] {
            match self.partial_rec(x, y, x != a)? {
                Out::Yes => return Ok(self.yes(a, b)),
                Out::Exceeded => return Ok(Out::Exceeded),
                Out::No => {}
            }
        }
        // 13
        let a_lit = matches!(self.node(a), Node::NatLit(_) | Node::StrLit(_) | Node::BytesLit(_));
        let b_lit = matches!(self.node(b), Node::NatLit(_) | Node::StrLit(_) | Node::BytesLit(_));
        if a_lit != b_lit {
            let (lit, other) = if a_lit { (a, b) } else { (b, a) };
            let h = self.head(other);
            let is_ctor_app = matches!(self.node(h), Node::Const(n, _) if self.env.ctor(n).is_some());
            if is_ctor_app {
                if let Some(c) = self.lit_to_ctor(lit)? {
                    match self.def_eq_core(c, other)? {
                        Out::Yes => return Ok(self.yes(a, b)),
                        Out::No => {}
                        Out::Exceeded => return Ok(Out::Exceeded),
                    }
                }
            }
        }
        // 14
        let ta = self.infer(a, false)?;
        if self.unit_like(ta)? {
            let tb = self.infer(b, false)?;
            match self.def_eq_core(ta, tb)? {
                Out::Yes => return Ok(self.yes(a, b)),
                Out::No => return Ok(Out::No),
                Out::Exceeded => return Ok(Out::Exceeded),
            }
        }
        Ok(Out::No)
    }
}
