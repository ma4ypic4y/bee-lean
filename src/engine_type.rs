//! Engine: the types of well typed terms, without checking them; proofs; types with one value.
use crate::clo::*;
use crate::engine_inst::*;
use crate::heap::*;
use crate::info::*;
use crate::kernel::*;
use crate::level::LNode;
use crate::pair::tele::PSORT_NONE;

impl Kernel {
    /// An environment of `len` slots for the engine; its number and first slot.
    #[inline(always)]
    pub(crate) fn e_env(&mut self, len: u32, ls: u32) -> (u32, u32) {
        let r = self.cl.new_env(len, ls);
        if self.cl.full {
            limit("too many closures")
        }
        r
    }
    // ------------------------------------------------------------------------------------------ closures
    /// Weak head form of a closure. The answer is a closure of a node without loose variables, or x itself when it does
    /// not move.
    pub(crate) fn e_whnf_clo(&mut self, x: Cl) -> Cl {
        let x = self.e_norm(x);
        if x.n != 0 {
            let t = nd(x.n).tag;
            if t == SORT || t == PI {
                return x;
            }
        }
        let n = self.e_force(x);
        Cl { n: self.e_whnf(n), e: 0, k: 0 }
    }
    /// The environment e with the first m arguments of the k of spine n (read in ex) behind its entries; there is room
    /// for all k.
    fn e_env_plus(&mut self, e: u32, n: u32, ex: u32, k: usize, m: usize) -> u32 {
        let o = *env(e);
        let (ne, off) = self.e_env(o.len + k as u32, o.ls);
        copy_slots(o.off, off, o.len);
        let mut x = n;
        for i in (0..k as u32).rev() {
            let r = nd(x);
            let y = nd(r.b);
            *slot(off + o.len + i) = if y.range == 0 && (y.flags & F_LP == 0 || env(ex).ls == 0) {
                [r.b, 0]
            } else if y.tag == BVAR {
                entry(ex, y.a)
            } else {
                [r.b, ex]
            };
            x = r.a;
        }
        unsafe { (*env_at(ne)).len = o.len + m as u32 };
        ne
    }
    /// The type of a closure as a closure: a variable has the type its entry has, the body of a lambda or a `let` is
    /// read with the arguments in its environment. No lambda is ever built to ask for its type.
    pub(crate) fn e_type_clo(&mut self, x: Cl) -> Cl {
        self.e_deep();
        if x.n == 0 {
            return Cl { n: self.cl.cells[self.cl.chain[x.e as usize] as usize].dom, e: ctx_env(x.e as usize), k: 0 };
        }
        let r = nd(x.n);
        match r.tag {
            BVAR => {
                let [n, e] = entry(x.e, r.a);
                if n != 0 && e == 0 {
                    return Cl { n: self.e_type(n), e: 0, k: 0 };
                }
                self.e_type_clo(Cl { n, e, k: 0 })
            }
            APP | CONST => {
                let h = nd(r.head);
                let k = nargs(x.n);
                // t: the type of what stands before the arguments from `first` on, e: its environment with room for
                // them
                let (mut t, mut e, mut first) = (0, 0, 0usize);
                match h.tag {
                    CONST => {
                        let i = inf(h.a);
                        if i.kind == K_NONE {
                            self.e_dead("a constant that is not declared");
                            return x;
                        }
                        let ls = self.e_const_sub(r.head, i, env(x.e).ls);
                        if k == 0 && ls == 0 {
                            return Cl { n: i.ty, e: 0, k: 0 };
                        }
                        t = i.ty;
                        e = self.e_env_plus(0, x.n, x.e, k, 0);
                        unsafe { (*env_at(e)).ls = ls };
                    }
                    LAM => {
                        let mut b = r.head;
                        while first < k && nd(b).tag == LAM {
                            b = nd(b).b;
                            first += 1
                        }
                        let ne = self.e_env_plus(x.e, x.n, x.e, k, first);
                        let y = self.e_type_clo(Cl { n: b, e: ne, k: 0 });
                        if first == k || self.en.over {
                            return y;
                        }
                        let y = self.e_no_var(y);
                        t = y.n;
                        e = self.e_env_plus(y.e, x.n, x.e, k, 0);
                    }
                    BVAR => {
                        let y = self.e_type_clo(Cl { n: r.head, e: x.e, k: 0 });
                        if self.en.over {
                            return y;
                        }
                        let y = self.e_no_var(y);
                        t = y.n;
                        e = self.e_env_plus(y.e, x.n, x.e, k, 0);
                    }
                    _ => {
                        let v = self.e_force(Cl { n: r.head, e: x.e, k: 0 });
                        t = self.e_type(v);
                        if self.en.over {
                            return x;
                        }
                        e = self.e_env_plus(0, x.n, x.e, k, 0);
                    }
                }
                let o = *env(e);
                let args = o.off + o.len;
                if first > 0 {
                    // the arguments used up by the lambdas are no part of the rest
                    unsafe { std::ptr::copy(SLOTS.add(args as usize + first), SLOTS.add(args as usize), k - first) }
                }
                let mut len = o.len;
                for i in 0..(k - first) as u32 {
                    let mut p = nd(t);
                    if p.tag != PI {
                        unsafe { (*env_at(e)).len = len };
                        let y = self.e_force(Cl { n: t, e, k: 0 });
                        let y = self.e_whnf(y);
                        p = nd(y);
                        if self.en.over {
                            return x;
                        }
                        if p.tag != PI {
                            self.e_dead("a term applied that is no function");
                            return x;
                        }
                        len = 0;
                        e = self.e_env(0, 0).0;
                        unsafe { (*env_at(e)).off = args + i };
                    }
                    t = p.b;
                    len += 1;
                }
                unsafe { (*env_at(e)).len = len };
                Cl { n: t, e, k: 0 }
            }
            LET => {
                let o = *env(x.e);
                let (ne, off) = self.e_env(o.len + 1, o.ls);
                copy_slots(o.off, off, o.len);
                *slot(off + o.len) = [r.b, x.e];
                self.e_type_clo(Cl { n: r.c, e: ne, k: 0 })
            }
            _ => {
                let v = self.e_force(x);
                Cl { n: self.e_type(v), e: 0, k: 0 }
            }
        }
    }
    /// A closure whose node is not the variable of the context itself.
    fn e_no_var(&mut self, y: Cl) -> Cl {
        if y.n != 0 {
            return y;
        }
        Cl { n: self.e_cell(y.e), e: 0, k: 0 }
    }

    // ------------------------------------------------------------------------------------------ nodes
    /// The type of a well typed node without loose variables; nothing is checked.
    pub(crate) fn e_type(&mut self, n: u32) -> u32 {
        let m = me(n).ty;
        if m != 0 {
            return m;
        }
        self.e_deep();
        let r = nd(n);
        let t = match r.tag {
            SORT => {
                let l = self.lv.mk(LNode::Succ(r.a));
                self.mk_sort(l)
            }
            CONST => {
                let i = inf(r.a);
                if i.kind == K_NONE {
                    self.e_dead("a constant that is not declared");
                    return n;
                }
                let ls = self.e_const_sub(n, i, 0);
                let p = self.en.ptop;
                self.e_inst(i.ty, p, 0, ls, 0)
            }
            CELL => r.a,
            NAT if self.en.k.nat != 0 => self.en.k.nat,
            STR if self.en.k.string != 0 => self.en.k.string,
            BYTES if self.en.k.bytes != 0 => self.en.k.bytes,
            APP => {
                let k = nargs(n);
                let p0 = self.en.ptop;
                let mut x = n;
                for i in (0..k).rev() {
                    let y = nd(x);
                    self.en.pool[p0 as usize + i] = y.b;
                    x = y.a
                }
                self.en.ptop += k as u32;
                let hr = nd(x);
                let (mut t, mut ls) = if hr.tag == CONST && inf(hr.a).kind != K_NONE {
                    let i = inf(hr.a);
                    (i.ty, self.e_const_sub(x, i, 0))
                } else {
                    (self.e_type(x), 0)
                };
                let (mut e, mut len) = (p0, 0u32);
                for i in 0..k as u32 {
                    if nd(t).tag != PI {
                        let y = self.e_inst(t, e, len, ls, 0);
                        t = self.e_whnf(y);
                        ls = 0;
                        e = p0 + i;
                        len = 0;
                        if self.en.over {
                            return n;
                        }
                        if nd(t).tag != PI {
                            self.e_dead("a term applied that is no function");
                            return n;
                        }
                    }
                    t = nd(t).b;
                    len += 1;
                }
                let r = self.e_inst(t, e, len, ls, 0);
                self.en.ptop = p0;
                r
            }
            LAM => {
                let c = self.mk_cell(r.a, r.cell as u32, 0);
                let b = self.e_inst1(r.b, c);
                let t = self.e_type(b);
                if self.en.over {
                    return n;
                }
                let t = self.e_abs(t, c, 0);
                self.mk_pi(r.a, t)
            }
            PI => {
                let u = self.e_sort(r.a);
                let c = self.mk_cell(r.a, r.cell as u32, 0);
                let b = self.e_inst1(r.b, c);
                let v = self.e_sort(b);
                if self.en.over {
                    return n;
                }
                let l = self.lv.mk(LNode::IMax(u, v));
                self.mk_sort(l)
            }
            LET => {
                let b = self.e_inst1(r.c, r.b);
                self.e_type(b)
            }
            PROJ => {
                let t = self.e_type(r.c);
                if self.en.over {
                    return n;
                }
                let t = self.e_whnf(t);
                if self.en.over {
                    return n;
                }
                let hr = nd(nd(t).head);
                let k = nargs(t);
                let s = inf(r.a);
                // without the flag only in a file older than format 3.2.0, a proof out of a proof: that it may stand
                // was asked when the term was checked (`proj_allowed`); its type is computed as always
                let may = s.flags & I_PROJ != 0 || !self.format_320 && s.nm == 1 && s.ni == 0;
                if hr.tag != CONST
                    || hr.a != r.a
                    || s.kind != K_IND
                    || !may
                    || s.nm == 0
                    || k != s.np as usize
                    || r.b >= inf(s.ind).nf as u32
                {
                    self.e_dead("a projection of a term that is no structure");
                    return n;
                }
                let ctor = inf(s.ind);
                let c = self.mk_const(s.ind, hr.b);
                let ls = self.e_const_sub(c, ctor, 0);
                let p0 = self.en.ptop;
                let mut ct = ctor.ty;
                for i in 0..k {
                    let x = e_arg(t, k, i);
                    self.e_push_pool(x);
                    if nd(ct).tag != PI {
                        self.e_dead("a constructor's type");
                        return n;
                    }
                    ct = nd(ct).b
                }
                for j in 0..r.b {
                    if nd(ct).tag != PI {
                        self.e_dead("a constructor's type");
                        return n;
                    }
                    ct = nd(ct).b;
                    let v = if nd(ct).mask & 1 != 0 { self.e_proj(r.a, j, r.c) } else { 0 };
                    self.e_push_pool(v);
                }
                if nd(ct).tag != PI {
                    self.e_dead("a constructor's type");
                    return n;
                }
                let l = self.en.ptop - p0;
                let y = self.e_inst(nd(ct).a, p0, l, ls, 0);
                self.en.ptop = p0;
                y
            }
            _ => {
                self.e_dead("a term without a type");
                return n;
            }
        };
        if !self.en.over {
            me(n).ty = t
        }
        t
    }
    /// The level of the sort of a type.
    pub(crate) fn e_sort(&mut self, n: u32) -> u32 {
        let t = self.e_type(n);
        if self.en.over {
            return 0;
        }
        let t = self.e_whnf(t);
        if self.en.over {
            return 0;
        }
        let r = nd(t);
        if r.tag != SORT {
            self.e_dead("the type of a type is no sort");
            return 0;
        }
        r.a
    }
    /// Test builds: the bit S_NOPROP says what the constant's own sort says, and n shows no more arguments than its type.
    #[cfg(any(audit, shadow, tiny))]
    #[inline(never)]
    pub(crate) fn judge_noprop(&mut self, name: u32, n: u32) {
        let i = self.tele(name);
        if i.kind == K_NONE || i.psort == PSORT_NONE || nargs(n) > i.arity as usize || self.e_zk(i.psort) != 2 {
            limit("AUDIT: a constant is marked as no proof and may be one")
        }
    }
    /// Is this term a proof: is its type a proposition for every assignment of the levels? "No" when it is not known.
    pub(crate) fn e_is_proof(&mut self, n: u32) -> bool {
        let mut x = n;
        while nd(x).tag == LAM {
            x = nd(x).b
        }
        let r = nd(x);
        let h = nd(r.head);
        if h.tag == CONST {
            // a node whose head is a CONST is an application or the constant itself, so the tag test below cannot fire
            let i = inf(h.a);
            // S_NOPROP: `psort` is never zero, and `arity < NARGS_MAX` when the bit is set, so the raw `nargs` byte is
            // exact (NARGS_MAX > arity: a spine that is full is too long)
            if i.seen & S_NOPROP != 0 && r.nargs as u16 <= i.arity {
                #[cfg(any(audit, shadow, tiny))]
                self.judge_noprop(h.a, x);
                return false;
            }
            let i = self.tele(h.a);
            // the record of a constant that is not there is all zero, and level 0 is Prop
            if i.kind == K_NONE {
                self.e_dead("a constant that is not declared");
                return false;
            }
            if i.psort != PSORT_NONE && nargs(x) <= i.arity as usize {
                return match self.e_zk(i.psort) {
                    1 => true,
                    2 => {
                        if i.arity < NARGS_MAX as u16 {
                            inf_mut(h.a).seen |= S_NOPROP
                        }
                        false
                    }
                    _ => {
                        let ls = self.e_const_sub(r.head, i, 0);
                        let l = self.lv.sub_level(i.psort, ls);
                        self.e_zk(l) == 1
                    }
                };
            }
        } else {
            match r.tag {
                SORT | PI | NAT | STR | BYTES => return false,
                _ => {}
            }
        }
        if x != n {
            return false;
        } // the body is asked again when the binders are gone
        let t = self.e_type(n);
        if self.en.over {
            return false;
        }
        let l = self.e_sort(t);
        !self.en.over && self.e_zk(l) == 1
    }
    /// Has this type at most one value (up to equality)?
    pub(crate) fn e_unit_like(&mut self, t: u32) -> bool {
        self.e_deep();
        let w = self.e_whnf(t);
        if self.en.over {
            return false;
        }
        let r = nd(w);
        let h = nd(r.head);
        if r.tag != PI && !(h.tag == CONST && inf(h.a).kind == K_IND && inf(h.a).flags & I_ETA != 0) {
            return false;
        }
        if let Some(&r) = self.en.unit.get(&w) {
            return r;
        }
        let ok = if r.tag == PI {
            let c = self.mk_cell(r.a, r.cell as u32, 0);
            let b = self.e_inst1(r.b, c);
            self.e_unit_like(b)
        } else {
            let i = inf(h.a);
            let c = inf(i.ind);
            let k = nargs(w);
            if i.nm == 0 || c.kind != K_CTOR || k != c.np as usize {
                return false;
            }
            let cn = self.mk_const(i.ind, h.b);
            let ls = self.e_const_sub(cn, c, 0);
            let p0 = self.en.ptop;
            let mut ct = c.ty;
            let mut ok = true;
            for i in 0..k {
                let x = e_arg(w, k, i);
                self.e_push_pool(x);
                if nd(ct).tag != PI {
                    ok = false;
                    break;
                }
                ct = nd(ct).b
            }
            for j in 0..c.nf as u32 {
                if !ok || nd(ct).tag != PI {
                    ok = false;
                    break;
                }
                let l = self.en.ptop - p0;
                let d = self.e_inst(nd(ct).a, p0, l, ls, 0);
                let s = self.e_sort(d);
                if self.en.over {
                    ok = false;
                    break;
                }
                if self.e_zk(s) != 1 && !self.e_unit_like(d) {
                    ok = false;
                    break;
                }
                let ce = self.mk_cell(d, r.cell as u32 + j, 0);
                self.e_push_pool(ce);
                ct = nd(ct).b;
            }
            self.en.ptop = p0;
            ok
        };
        if self.en.over {
            return false;
        }
        self.en.unit.insert(w, ok);
        ok
    }
}
