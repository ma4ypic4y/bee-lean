//! Substitution. All functions share work over the DAG and return the same id when nothing changes.
use crate::heap::Node;
use crate::kernel::*;

pub const INST_MEMO: usize = 1 << 15;

#[inline]
fn slot(k: &InstKey) -> usize {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut h = ((k.e as u64) << 32 | (k.off ^ k.vals[2]) as u64).wrapping_mul(K);
    h = (h ^ (h >> 32) ^ ((k.vals[0] as u64) << 32 | k.vals[1] as u64)).wrapping_mul(K);
    (h >> 40) as usize & (INST_MEMO - 1)
}

impl Kernel {
    /// The loose variable 0 of `e` becomes `v`, the others move down by one. `v` may have loose variables itself only
    /// if `e` is the body of a binder that stays in the same place (then they are lifted correctly).
    pub fn instantiate(&mut self, e: ExprId, v: ExprId) -> ExprId {
        self.instantiate_rev(e, &[v])
    }

    /// The loose variable `i` becomes `vs[n-1-i]` (so `vs` are the arguments in the order of the binders, outermost
    /// first); variables from `n` on move down by `n`.
    pub fn instantiate_rev(&mut self, e: ExprId, vs: &[ExprId]) -> ExprId {
        if self.ex.loose(e) == 0 || vs.is_empty() {
            return e;
        }
        self.dm_inst.start();
        let mut memo = std::mem::take(&mut self.dm_inst);
        let r = self.inst_go(e, vs, 0, &mut memo);
        self.dm_inst = memo;
        r
    }

    #[inline(always)]
    fn inst_go(&mut self, e: ExprId, vs: &[ExprId], off: u32, memo: &mut Dmemo) -> ExprId {
        if self.ex.loose(e) <= off {
            return e;
        }
        self.inst_go_open(e, vs, off, memo)
    }

    #[inline(never)]
    fn inst_go_open(&mut self, e: ExprId, vs: &[ExprId], off: u32, memo: &mut Dmemo) -> ExprId {
        let n = self.node(e);
        if let Node::BVar(i) = n {
            let i = i - off;
            let k = vs.len() as u32;
            return if i < k { self.lift(vs[(k - 1 - i) as usize], 0, off) } else { self.mk_bvar(i - k + off) };
        }
        // The result depends on `e`, `off` and the values of the variables that occur in `e`. When these are few, it is
        // remembered from one call to the next: most of a body does not mention the arguments that change.
        if let Some(k) = self.inst_key(e, vs, off) {
            let s = slot(&k);
            let (k2, r) = self.inst_memo[s];
            if k2 == k {
                return r;
            }
            let r = self.map_children(e, |k, c, under| k.inst_go(c, vs, off + under, memo));
            self.inst_memo[s] = (k, r);
            return r;
        }
        let key = ((e as u64) << 32) | off as u64;
        if let Some(r) = memo.get(key) {
            return r;
        }
        let r = self.map_children(e, |k, c, under| k.inst_go(c, vs, off + under, memo));
        memo.put(key, r);
        r
    }

    /// The key of `inst_memo`, if all variables of `e` are known, get a value from `vs`, and are at most three.
    #[inline]
    fn inst_key(&self, e: ExprId, vs: &[ExprId], off: u32) -> Option<InstKey> {
        let r = crate::heap::nd(e);
        if r.flags & crate::heap::F_WIDE != 0 {
            return None;
        }
        if off >= crate::heap::MASK_BITS {
            return None;
        }
        let mut set = r.mask >> off;
        if set.count_ones() > 3 {
            return None;
        }
        let mut k = InstKey { e, off, vals: [0; 3], era: self.ex.era };
        let mut n = 0;
        while set != 0 {
            let i = set.trailing_zeros() as usize;
            if i >= vs.len() {
                return None;
            }
            k.vals[n] = vs[vs.len() - 1 - i];
            n += 1;
            set &= set - 1;
        }
        Some(k)
    }

    /// Loose variables from `from` on move up by `by`.
    pub fn lift(&mut self, e: ExprId, from: u32, by: u32) -> ExprId {
        if by == 0 || self.ex.loose(e) <= from {
            return e;
        }
        self.dm_lift.start();
        let mut memo = std::mem::take(&mut self.dm_lift);
        let r = self.lift_go(e, from, by, &mut memo);
        self.dm_lift = memo;
        r
    }
    fn lift_go(&mut self, e: ExprId, from: u32, by: u32, memo: &mut Dmemo) -> ExprId {
        if self.ex.loose(e) <= from {
            return e;
        }
        if let Node::BVar(i) = self.node(e) {
            return self.mk_bvar(i + by);
        }
        let key = ((e as u64) << 32) | from as u64;
        if let Some(r) = memo.get(key) {
            return r;
        }
        let r = self.map_children(e, |k, c, under| k.lift_go(c, from + under, by, memo));
        memo.put(key, r);
        r
    }

    /// Free variables become bound: with `fs = [x, y]` (outermost binder first) `y` becomes the loose variable 0 and
    /// `x` 1; loose variables that were there move up by `fs.len()`.
    pub fn abstract_fvars(&mut self, e: ExprId, fs: &[ExprId]) -> ExprId {
        if fs.is_empty() {
            return e;
        }
        self.dm_abs.start();
        let mut memo = std::mem::take(&mut self.dm_abs);
        let r = self.abs_go(e, fs, 0, &mut memo);
        self.dm_abs = memo;
        r
    }
    #[inline(always)]
    fn abs_go(&mut self, e: ExprId, fs: &[ExprId], off: u32, memo: &mut Dmemo) -> ExprId {
        if !self.ex.has_fvar(e) && self.ex.loose(e) <= off {
            return e;
        }
        self.abs_go_open(e, fs, off, memo)
    }

    #[inline(never)]
    fn abs_go_open(&mut self, e: ExprId, fs: &[ExprId], off: u32, memo: &mut Dmemo) -> ExprId {
        match self.node(e) {
            Node::BVar(i) => return self.mk_bvar(i + fs.len() as u32), // i >= off here
            Node::FVar(..) => {
                return match fs.iter().rposition(|&x| x == e) {
                    Some(p) => self.mk_bvar(off + (fs.len() - 1 - p) as u32),
                    None => e,
                }
            }
            _ => {}
        }
        let key = ((e as u64) << 32) | off as u64;
        if let Some(r) = memo.get(key) {
            return r;
        }
        let r = self.map_children(e, |k, c, under| k.abs_go(c, fs, off + under, memo));
        memo.put(key, r);
        r
    }

    /// `fun (x : tx) (y : ty) => b` from free variables `fs = [x, y]`; `pi` makes `∀` instead. The variables' own
    /// types are abstracted as well.
    pub fn bind(&mut self, fs: &[ExprId], b: ExprId, pi: bool) -> ExprId {
        let mut r = self.abstract_fvars(b, fs);
        for i in (0..fs.len()).rev() {
            let Node::FVar(_, ty, _) = self.node(fs[i]) else { panic!("bind: not a free variable") };
            let ty = self.abstract_fvars(ty, &fs[..i]);
            r = if pi { self.mk_pi(ty, r) } else { self.mk_lam(ty, r) };
        }
        r
    }

    /// Put levels for level parameters.
    pub fn inst_levels(&mut self, e: ExprId, params: &[NameId], ls: LevelsId) -> ExprId {
        if params.is_empty() || !self.ex.has_param(e) {
            return e;
        }
        let mut memo = IdMap::default();
        self.lev_go(e, params, ls, &mut memo)
    }
    fn lev_go(&mut self, e: ExprId, ps: &[NameId], ls: LevelsId, memo: &mut IdMap<ExprId, ExprId>) -> ExprId {
        if !self.ex.has_param(e) {
            return e;
        }
        if let Some(&r) = memo.get(&e) {
            return r;
        }
        let r = match self.node(e) {
            Node::Sort(l) => {
                let l = self.lv.subst(l, ps, ls);
                self.mk_sort(l)
            }
            Node::Const(n, us) => {
                let us = self.lv.subst_list(us, ps, ls);
                self.mk_const(n, us)
            }
            _ => self.map_children(e, |k, c, _| k.lev_go(c, ps, ls, memo)),
        };
        memo.insert(e, r);
        r
    }

    /// Rebuild a node from its children after `f(self, child, 1 if under a binder of this node else 0)`. Leaves come
    /// back unchanged (a free variable's type is not a child).
    pub fn map_children(&mut self, e: ExprId, mut f: impl FnMut(&mut Kernel, ExprId, u32) -> ExprId) -> ExprId {
        match self.node(e) {
            Node::App(a, b) => {
                let (x, y) = (f(self, a, 0), f(self, b, 0));
                if x == a && y == b {
                    e
                } else {
                    self.mk_app(x, y)
                }
            }
            Node::Lam(a, b) => {
                let (x, y) = (f(self, a, 0), f(self, b, 1));
                if x == a && y == b {
                    e
                } else {
                    self.mk_lam(x, y)
                }
            }
            Node::Pi(a, b) => {
                let (x, y) = (f(self, a, 0), f(self, b, 1));
                if x == a && y == b {
                    e
                } else {
                    self.mk_pi(x, y)
                }
            }
            Node::Let(a, v, b) => {
                let (x, w, y) = (f(self, a, 0), f(self, v, 0), f(self, b, 1));
                if x == a && w == v && y == b {
                    e
                } else {
                    self.mk_let(x, w, y)
                }
            }
            Node::Proj(s, i, a) => {
                let x = f(self, a, 0);
                if x == a {
                    e
                } else {
                    self.mk_proj(s, i, x)
                }
            }
            _ => e,
        }
    }

    /// Beta-reduce an application given as head and arguments, as long as the head is a lambda and arguments are left.
    /// The result is given the same way: the applications along its spine are not built.
    pub fn beta_spine(&mut self, mut f: ExprId, mut args: Vec<ExprId>) -> (ExprId, Vec<ExprId>) {
        loop {
            let (mut b, mut n) = (f, 0);
            while n < args.len() {
                let Node::Lam(_, body) = self.node(b) else { break };
                b = body;
                n += 1;
            }
            if n == 0 {
                return (f, args);
            }
            let (h, mut out) = self.spine(b);
            out.reserve_exact(args.len() - n);
            self.dm_inst.start();
            let mut memo = std::mem::take(&mut self.dm_inst);
            for x in out.iter_mut() {
                *x = self.inst_go(*x, &args[..n], 0, &mut memo);
            }
            let h = self.inst_go(h, &args[..n], 0, &mut memo);
            self.dm_inst = memo;
            out.extend_from_slice(&args[n..]);
            // the head may have been a variable: what was put in brings its own spine
            let (h, more) = self.spine(h);
            f = h;
            args = if more.is_empty() { out } else { [more, out].concat() };
        }
    }

    /// `(fun x y => b) a1 a2 a3` to `b[a1, a2] a3`, as long as the head is a lambda and arguments are left.
    pub fn beta(&mut self, f: ExprId, args: &[ExprId]) -> ExprId {
        let (mut b, mut n) = (f, 0);
        while n < args.len() {
            let Node::Lam(_, body) = self.node(b) else { break };
            b = body;
            n += 1;
        }
        let r = self.instantiate_rev(b, &args[..n]);
        if n == args.len() {
            return r;
        }
        if n > 0 && matches!(self.node(r), Node::Lam(..)) {
            return self.beta(r, &args[n..]);
        }
        self.mk_apps(r, &args[n..])
    }
}
