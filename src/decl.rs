//! Checking and adding one declaration.
use crate::env::*;
use crate::heap::Node;
use crate::kernel::*;
use crate::level::LNode;

impl Kernel {
    /// Before anything else for every term of a declaration: no loose bound variable; every level parameter is one of
    /// `uparams`; every constant exists and gets as many levels as it declares; literals only when the prelude allows
    /// them; every projection names a structure with projections and a field in range. Walks each node once.
    pub fn check_closed_and_known(&mut self, e: ExprId, uparams: &[NameId]) -> R<()> {
        if self.ex.loose(e) != 0 {
            return reject("loose bound variable");
        }
        let mut visited: IdSet<ExprId> = IdSet::default();
        let mut stack: Vec<ExprId> = vec![e];
        while let Some(x) = stack.pop() {
            if !visited.insert(x) {
                continue;
            }
            self.guard()?;
            match self.node(x) {
                Node::BVar(_) => {}
                Node::FVar(_, ty, val) => {
                    stack.push(ty);
                    if val != crate::heap::NONE {
                        stack.push(val);
                    }
                }
                Node::Sort(l) => {
                    if !self.lv.params_within(l, uparams) {
                        return reject("unknown universe level parameter");
                    }
                }
                Node::Const(n, ls) => {
                    let nup = match self.env.get(n) {
                        Some(d) => d.uparams.len(),
                        None => return reject("unknown constant"),
                    };
                    let us = self.lv.list(ls);
                    if us.len() != nup {
                        return reject("constant given the wrong number of universe levels");
                    }
                    for &l in us {
                        if !self.lv.params_within(l, uparams) {
                            return reject("unknown universe level parameter");
                        }
                    }
                }
                Node::App(a, b) => {
                    stack.push(a);
                    stack.push(b);
                }
                Node::Lam(a, b) | Node::Pi(a, b) => {
                    stack.push(a);
                    stack.push(b);
                }
                Node::Let(a, v, b) => {
                    stack.push(a);
                    stack.push(v);
                    stack.push(b);
                }
                Node::Proj(s, i, x) => {
                    let (has_proj, ctor) = match self.env.induct(s) {
                        // in a file without the flags `proj_allowed` decides, where the type of x is known
                        Some(ind) => (
                            ind.flags.has_projections
                                || !self.format_320 && ind.num_indices == 0 && ind.ctors.len() == 1,
                            ind.ctors.first().copied(),
                        ),
                        None => (false, None),
                    };
                    if !has_proj {
                        return reject("projection of a type without projections");
                    }
                    let Some(c) = ctor else {
                        return reject("projection of a type without a constructor");
                    };
                    let nf = match self.env.ctor(c) {
                        Some(ct) => ct.num_fields,
                        None => return reject("projection of a type without a constructor"),
                    };
                    if i >= nf {
                        return reject("projection index out of range");
                    }
                    stack.push(x);
                }
                Node::NatLit(_) => {
                    if !self.pre.nat_ok {
                        if self.pre.unknown {
                            return decline("cannot judge the Nat prelude shape");
                        }
                        return reject("Nat literal without a genuine Nat");
                    }
                }
                Node::StrLit(_) => {
                    if !self.pre.string_ok {
                        if self.pre.unknown {
                            return decline("cannot judge the String prelude shape");
                        }
                        return reject("String literal without a genuine String");
                    }
                }
                Node::BytesLit(_) => {
                    if !self.pre.bytes_ok {
                        if self.pre.unknown {
                            return decline("cannot judge the ByteArray prelude shape");
                        }
                        return reject("ByteArray literal without a genuine ByteArray");
                    }
                }
            }
        }
        Ok(())
    }

    /// No name twice.
    pub fn check_uparams(&mut self, uparams: &[NameId]) -> R<()> {
        if crate::level::distinct(uparams) {
            Ok(())
        } else {
            reject("duplicate universe level parameter")
        }
    }

    /// What every declaration needs before its value: a new name, distinct level parameters, a statement that is a
    /// type. The answer: the interned parameters and the level of the statement's sort.
    fn statement(&mut self, name: NameId, uparams: &[NameId], ty: ExprId) -> R<(u32, LevelId)> {
        #[cfg(audit)]
        crate::engine::audit_count::begin(name, &self.nm);
        if self.env.get(name).is_some() {
            return reject("a name is declared twice");
        }
        self.check_uparams(uparams)?;
        let up = self.lv.params_id(uparams);
        Ok((up, self.check_type(ty, up)?))
    }
    pub fn add_axiom(&mut self, name: NameId, uparams: Vec<NameId>, ty: ExprId) -> R<()> {
        let (up, _) = self.statement(name, &uparams, ty)?;
        self.asks(&[ty]);
        self.env.add(Decl { name, uparams, ty, kind: Kind::Axiom }, up)
    }
    pub fn add_def(&mut self, name: NameId, uparams: Vec<NameId>, ty: ExprId, value: ExprId, hint: Hint) -> R<()> {
        let (up, _) = self.statement(name, &uparams, ty)?;
        self.check_value(value, up, ty)?;
        self.asks(&[ty, value]);
        self.env.add(Decl { name, uparams, ty, kind: Kind::Def { value, hint } }, up)
    }
    /// The type must be a proposition.
    pub fn add_thm(&mut self, name: NameId, uparams: Vec<NameId>, ty: ExprId, value: ExprId) -> R<()> {
        let (up, l) = self.statement(name, &uparams, ty)?;
        if !self.lv.is_zero(l) {
            return reject("the type of a theorem is not a proposition");
        }
        self.check_value(value, up, ty)?;
        self.asks(&[ty, value]);
        self.env.add(Decl { name, uparams, ty, kind: Kind::Thm }, up)
    }
    pub fn add_opaque(&mut self, name: NameId, uparams: Vec<NameId>, ty: ExprId, value: ExprId) -> R<()> {
        let (up, _) = self.statement(name, &uparams, ty)?;
        self.check_value(value, up, ty)?;
        self.asks(&[ty, value]);
        self.env.add(Decl { name, uparams, ty, kind: Kind::Opaque }, up)
    }

    /// The four constants of quotients, in the order type, mk, lift, ind, each exactly as Lean defines it (name, level
    /// parameters, type). `Eq` must be declared as in Lean before `Quot.lift`. Everything else is rejected.
    pub fn add_quot(&mut self, name: NameId, uparams: Vec<NameId>, ty: ExprId, kind: QuotKind) -> R<()> {
        #[cfg(audit)]
        crate::engine::audit_count::begin(name, &self.nm);
        let q = self.nm.dotted("Quot");
        let qmk = self.nm.dotted("Quot.mk");
        let qlift = self.nm.dotted("Quot.lift");
        let qind = self.nm.dotted("Quot.ind");
        let expected_name = match kind {
            QuotKind::Type => q,
            QuotKind::Mk => qmk,
            QuotKind::Lift => qlift,
            QuotKind::Ind => qind,
        };
        if name != expected_name {
            return reject("quotient declaration has the wrong name");
        }
        if self.env.get(name).is_some() {
            return reject("a name is declared twice");
        }
        let want = match kind {
            QuotKind::Lift => 2,
            _ => 1,
        };
        if uparams.len() != want {
            return reject("quotient declaration has the wrong number of universe levels");
        }
        self.check_uparams(&uparams)?;
        // Lean has the four constants of its own and compares: these names are part of them
        let called = [self.nm.dotted("u"), self.nm.dotted("v")];
        if uparams != called[..want] {
            return reject("quotient declaration has other names for its universe levels");
        }
        self.check_closed_and_known(ty, &uparams)?;
        let mut early = false;
        let is_kind = |k: &Kind, want: QuotKind| matches!(k, Kind::Quot(qk) if *qk == want);
        match kind {
            QuotKind::Type => {}
            QuotKind::Mk => match self.env.get(q).map(|d| &d.kind) {
                Some(k) if is_kind(k, QuotKind::Type) => {}
                _ => return reject("Quot.mk requires a genuine quot Quot"),
            },
            QuotKind::Lift => {
                match self.env.get(q).map(|d| &d.kind) {
                    Some(k) if is_kind(k, QuotKind::Type) => {}
                    _ => return reject("Quot.lift requires a genuine quot Quot"),
                }
                match self.env.get(qmk).map(|d| &d.kind) {
                    Some(k) if is_kind(k, QuotKind::Mk) => {}
                    _ => return reject("Quot.lift requires a genuine quot Quot.mk"),
                }
                self.check_genuine_eq()?;
            }
            QuotKind::Ind => {
                match self.env.get(q).map(|d| &d.kind) {
                    Some(k) if is_kind(k, QuotKind::Type) => {}
                    _ => return reject("Quot.ind requires a genuine quot Quot"),
                }
                match self.env.get(qmk).map(|d| &d.kind) {
                    Some(k) if is_kind(k, QuotKind::Mk) => {}
                    _ => return reject("Quot.ind requires a genuine quot Quot.mk"),
                }
                match self.env.get(qlift).map(|d| &d.kind) {
                    Some(k) if is_kind(k, QuotKind::Lift) => {}
                    None => early = true,
                    _ => return reject("Quot.ind requires a genuine quot Quot.lift"),
                }
            }
        }
        let expected = self.quot_expected_type(kind, &uparams);
        if !self.same_term(ty, expected) {
            // Older exports (format 3.1.0, before Lean PR #15023) declare `Quot` with result `Sort u`.
            let old_ok = !self.format_320 && kind == QuotKind::Type && {
                let old = self.quot_type_old(&uparams);
                self.same_term(ty, old)
            };
            if !old_ok {
                return reject("quotient declaration has not the genuine type");
            }
        }
        let tt = self.infer(ty, true)?;
        self.ensure_sort(tt)?;
        if early {
            return decline("Quot.ind in front of Quot.lift");
        }
        self.add_decl(Decl { name, uparams, ty, kind: Kind::Quot(kind) })
    }

    /// The older genuine type of `Quot` (format 3.1.0): `∀ α : Sort u, (α → α → Prop) → Sort u`.
    fn quot_type_old(&mut self, uparams: &[NameId]) -> ExprId {
        let u = self.lv.mk(LNode::Param(uparams[0]));
        let sort_u = self.mk_sort(u);
        let b0 = self.mk_bvar(0);
        let b1 = self.mk_bvar(1);
        let s0 = self.mk_sort(0);
        let rel_inner = self.mk_pi(b1, s0);
        let rel = self.mk_pi(b0, rel_inner);
        let inner = self.mk_pi(rel, sort_u);
        self.mk_pi(sort_u, inner)
    }

    /// The genuine type of one of the four quotient constants, built from the declared level parameter names.
    fn quot_expected_type(&mut self, kind: QuotKind, uparams: &[NameId]) -> ExprId {
        let u = self.lv.mk(LNode::Param(uparams[0]));
        let sort_u = self.mk_sort(u);
        let b0 = self.mk_bvar(0);
        let b1 = self.mk_bvar(1);
        let s0 = self.mk_sort(0);
        let rel_inner = self.mk_pi(b1, s0);
        let rel = self.mk_pi(b0, rel_inner);
        let q_name = self.nm.dotted("Quot");
        let qmk_name = self.nm.dotted("Quot.mk");
        let eq_name = self.nm.dotted("Eq");
        let list_u = self.lv.mk_list(&[u]);
        let q_u = self.mk_const(q_name, list_u);
        match kind {
            QuotKind::Type => {
                let one = self.lv.mk(LNode::Succ(0));
                let lm = self.lv.mk(LNode::Max(one, u));
                let s_lm = self.mk_sort(lm);
                let inner = self.mk_pi(rel, s_lm);
                self.mk_pi(sort_u, inner)
            }
            QuotKind::Mk => {
                let b2 = self.mk_bvar(2);
                let b1 = self.mk_bvar(1);
                let qa = self.mk_app(q_u, b2);
                let body = self.mk_app(qa, b1);
                let pi = self.mk_pi(b1, body);
                let inner = self.mk_pi(rel, pi);
                self.mk_pi(sort_u, inner)
            }
            QuotKind::Lift => {
                let v = self.lv.mk(LNode::Param(uparams[1]));
                let sort_v = self.mk_sort(v);
                let list_v = self.lv.mk_list(&[v]);
                let eq_v = self.mk_const(eq_name, list_v);
                // f : α → β, at depth 3 (α, r, β)
                let b2 = self.mk_bvar(2);
                let b1 = self.mk_bvar(1);
                let f_type = self.mk_pi(b2, b1);
                // h : ∀ a b : α, r a b → Eq.{v} β (f a) (f b), at depth 4 (α, r, β, f)
                let b4 = self.mk_bvar(4);
                let b1 = self.mk_bvar(1);
                let b0 = self.mk_bvar(0);
                let t = self.mk_app(b4, b1);
                let r_ab = self.mk_app(t, b0);
                let b4 = self.mk_bvar(4);
                let eq_beta = self.mk_app(eq_v, b4);
                let b3 = self.mk_bvar(3);
                let b2 = self.mk_bvar(2);
                let fa = self.mk_app(b3, b2);
                let b1 = self.mk_bvar(1);
                let fb = self.mk_app(b3, b1);
                let eq_fa = self.mk_app(eq_beta, fa);
                let eq_fa_fb = self.mk_app(eq_fa, fb);
                let h_body = self.mk_pi(r_ab, eq_fa_fb); // depth 6 (α, r, β, f, a, b)
                let b4 = self.mk_bvar(4);
                let h_b = self.mk_pi(b4, h_body); // depth 5 (α, r, β, f, a)
                let b3 = self.mk_bvar(3);
                let h_type = self.mk_pi(b3, h_b); // depth 4 (α, r, β, f)
                                                  // q : Quot α r → β, at depth 5 (α, r, β, f, h)
                let b4 = self.mk_bvar(4);
                let b3 = self.mk_bvar(3);
                let qa = self.mk_app(q_u, b4);
                let q_dom = self.mk_app(qa, b3);
                let b3 = self.mk_bvar(3);
                let q_type = self.mk_pi(q_dom, b3);
                let h_pi = self.mk_pi(h_type, q_type); // depth 4
                let f_pi = self.mk_pi(f_type, h_pi); // depth 3
                let beta_pi = self.mk_pi(sort_v, f_pi); // depth 2
                let r_pi = self.mk_pi(rel, beta_pi); // depth 1
                self.mk_pi(sort_u, r_pi)
            }
            QuotKind::Ind => {
                let qmk_u = self.mk_const(qmk_name, list_u);
                // β : Quot α r → Prop, at depth 2 (α, r)
                let b1 = self.mk_bvar(1);
                let b0 = self.mk_bvar(0);
                let qa = self.mk_app(q_u, b1);
                let qar = self.mk_app(qa, b0);
                let s0 = self.mk_sort(0);
                let beta_dom = self.mk_pi(qar, s0);
                // mk : ∀ a : α, β (Quot.mk α r a), at depth 3 (α, r, β)
                let b3 = self.mk_bvar(3);
                let b2 = self.mk_bvar(2);
                let b0 = self.mk_bvar(0);
                let t = self.mk_app(qmk_u, b3);
                let t = self.mk_app(t, b2);
                let t = self.mk_app(t, b0);
                let b1 = self.mk_bvar(1);
                let mk_body = self.mk_app(b1, t);
                let b2 = self.mk_bvar(2);
                let mk_dom = self.mk_pi(b2, mk_body);
                // q : Quot α r → β q, at depth 4 (α, r, β, mk)
                let b3 = self.mk_bvar(3);
                let b2 = self.mk_bvar(2);
                let qa = self.mk_app(q_u, b3);
                let qar = self.mk_app(qa, b2);
                let b2 = self.mk_bvar(2);
                let b0 = self.mk_bvar(0);
                let q_res = self.mk_app(b2, b0);
                let q_dom = self.mk_pi(qar, q_res);
                let mk_pi_node = self.mk_pi(mk_dom, q_dom); // depth 3
                let beta_pi = self.mk_pi(beta_dom, mk_pi_node); // depth 2
                let r_pi = self.mk_pi(rel, beta_pi); // depth 1
                self.mk_pi(sort_u, r_pi)
            }
        }
    }

    /// `Eq` must be the genuine inductive type before `Quot.lift` is accepted. Lean asks its type and the type of its
    /// one constructor and no more, so an `Eq` with its parameters as indices, with another name for the constructor or in
    /// a block with another type passes there. No export that we know has one: no answer.
    fn check_genuine_eq(&mut self) -> R<()> {
        let eq = self.nm.dotted("Eq");
        let rec = self.nm.dotted("Eq.rec");
        let (uparams, ty, ind) = match self.env.get(eq) {
            Some(d) => match &d.kind {
                Kind::Induct(i) => (d.uparams.clone(), d.ty, (**i).clone()),
                _ => return reject("Eq is not an inductive type"),
            },
            None => return reject("Eq is not declared"),
        };
        if uparams.len() != 1 {
            return reject("Eq has the wrong number of universe levels");
        }
        let u = self.lv.mk(LNode::Param(uparams[0]));
        let sort_u = self.mk_sort(u);
        let list_u = self.lv.mk_list(&[u]);
        let eq_u = self.mk_const(eq, list_u);
        let expected_ty = {
            let b0 = self.mk_bvar(0);
            let b1 = self.mk_bvar(1);
            let s0 = self.mk_sort(0);
            let inner = self.mk_pi(b1, s0);
            let mid = self.mk_pi(b0, inner);
            self.mk_pi(sort_u, mid)
        };
        if !self.same_term(ty, expected_ty) {
            return reject("Eq has not the genuine type");
        }
        let &[refl] = &ind.ctors[..] else {
            return reject("Eq has not one constructor");
        };
        let expected_refl = {
            let b1 = self.mk_bvar(1);
            let b0 = self.mk_bvar(0);
            let t = self.mk_app(eq_u, b1);
            let t = self.mk_app(t, b0);
            let t = self.mk_app(t, b0);
            let b0 = self.mk_bvar(0);
            let mid = self.mk_pi(b0, t);
            self.mk_pi(sort_u, mid)
        };
        let (refl_up, refl_ty, refl_ctor) = match self.env.get(refl) {
            Some(d) => match &d.kind {
                Kind::Ctor(c) => (d.uparams.clone(), d.ty, c.clone()),
                _ => return reject("the constructor of Eq is not a constructor"),
            },
            None => return reject("the constructor of Eq is not declared"),
        };
        if refl_up != uparams || !self.same_term(refl_ty, expected_refl) {
            return reject("the constructor of Eq has not the genuine type");
        }
        // Lean asks no more; what follows is asked for ourselves
        let flags = Flags {
            is_rec: false,
            is_impredicative: false,
            is_k: true,
            has_projections: false,
            has_eta: false,
            has_large_elim: true,
        };
        let type_ok = ind.num_params == 2
            && ind.num_indices == 1
            && ind.num_nested == 0
            && ind.all == [eq]
            && ind.flags == flags
            && ind.level == 0;
        let refl_ok = refl == self.nm.dotted("Eq.refl")
            && refl_ctor.induct == eq
            && refl_ctor.cidx == 0
            && refl_ctor.num_params == 2
            && refl_ctor.num_fields == 0;
        let rec_ok = match self.env.get(rec).map(|d| &d.kind) {
            Some(Kind::Rec(r)) => {
                r.major == eq
                    && r.num_params == 2
                    && r.num_indices == 1
                    && r.num_motives == 1
                    && r.num_minors == 1
                    && r.k
                    && r.rules.len() == 1
                    && r.rules[0].ctor == refl
                    && r.rules[0].num_fields == 0
            }
            _ => false,
        };
        if !(type_ok && refl_ok && rec_ok) {
            return decline("Eq is declared otherwise than in Lean's library");
        }
        Ok(())
    }
}
