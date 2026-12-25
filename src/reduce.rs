//! Weak head reduction.
use crate::env::{Kind, QuotKind};
use crate::heap::{Node, NONE};
use crate::kernel::*;
use crate::nat::Nat;
use crate::native::Long;
use crate::prelude::Op;
use std::rc::Rc;

#[inline]
fn cheap_normal(n: Node) -> bool {
    matches!(n, Node::Sort(_) | Node::Pi(..) | Node::Lam(..) | Node::NatLit(_) | Node::StrLit(_) | Node::BytesLit(_))
}

impl Kernel {
    /// Beta, zeta (`let`, and free variables that have a value), projections, recursors, quotients. No unfolding of
    /// constants, and no native arithmetic. With `cheap` the structure of a projection and the major premise of a
    /// recursor are themselves reduced by `whnf_core` only, not by `whnf`.
    pub fn whnf_core(&mut self, e: ExprId, cheap: bool) -> R<ExprId> {
        if cheap_normal(self.node(e)) {
            return Ok(e);
        }
        if cheap {
            if let Some(&r) = self.c.whnf_core_cheap.get(&e) {
                return Ok(r);
            }
        } else if let Some(&r) = self.c.whnf_core.get(&e) {
            return Ok(r);
        }
        let r = self.whnf_core_go(e, cheap)?;
        if cheap {
            self.c.whnf_core_cheap.insert(e, r);
        } else {
            self.c.whnf_core.insert(e, r);
        }
        Ok(r)
    }

    fn whnf_core_go(&mut self, e: ExprId, cheap: bool) -> R<ExprId> {
        let (mut head, mut args) = self.spine(e);
        loop {
            self.guard()?;
            match self.node(head) {
                Node::Lam(..) => {
                    if args.is_empty() {
                        return Ok(head);
                    }
                    (head, args) = self.beta_spine(head, args);
                }
                Node::Let(_, v, body) => {
                    let t = self.instantiate(body, v);
                    let (h, mut a) = self.spine(t);
                    a.extend_from_slice(&args);
                    head = h;
                    args = a;
                }
                Node::FVar(_, _, val) if val != NONE => {
                    let (h, mut a) = self.spine(val);
                    a.extend_from_slice(&args);
                    head = h;
                    args = a;
                }
                Node::Proj(s, i, x) => {
                    let x2 = if cheap { self.whnf_core(x, true)? } else { self.whnf(x)? };
                    match self.reduce_proj(i, x2)? {
                        Some(f) => {
                            let (h, mut a) = self.spine(f);
                            a.extend_from_slice(&args);
                            head = h;
                            args = a;
                        }
                        None => {
                            let p = self.mk_proj(s, i, x);
                            return Ok(self.mk_apps(p, &args));
                        }
                    }
                }
                Node::Const(n, _) => {
                    let is_rc = matches!(
                        self.env.get(n).map(|d| &d.kind),
                        Some(Kind::Rec(_)) | Some(Kind::Quot(QuotKind::Lift)) | Some(Kind::Quot(QuotKind::Ind))
                    );
                    if !is_rc {
                        return Ok(self.mk_apps(head, &args));
                    }
                    match self.reduce_rec(head, &args, cheap)? {
                        Some((h, a)) => {
                            let (h, mut front) = self.spine(h);
                            head = h;
                            args = if front.is_empty() {
                                a
                            } else {
                                front.extend_from_slice(&a);
                                front
                            };
                        }
                        None => return Ok(self.mk_apps(head, &args)),
                    }
                }
                _ => return Ok(self.mk_apps(head, &args)),
            }
        }
    }

    /// Full weak head normal form: `whnf_core`, native operations, unfolding, until nothing moves.
    pub fn whnf(&mut self, e: ExprId) -> R<ExprId> {
        if cheap_normal(self.node(e)) {
            return Ok(e);
        }
        if let Some(&r) = self.c.whnf.get(&e) {
            return Ok(r);
        }
        let mut cur = e;
        let mut seen: Vec<ExprId> = Vec::new();
        loop {
            self.guard()?;
            if cur != e {
                if let Some(&r) = self.c.whnf.get(&cur) {
                    cur = r;
                    break;
                }
                seen.push(cur);
            }
            let r = self.whnf_core_fast(cur, false)?;
            if r != cur {
                cur = r;
            }
            if cheap_normal(self.node(cur)) {
                break;
            }
            // A constructor application is in weak head normal form: never reduce inside it. `Nat.succ` is the one
            // exception: a closed `Nat.succ a` is computed natively when `a` is a literal (so `OfNat.ofNat` numerals
            // reduce). Over a term with free variables it is computed when that comes to a literal within a limit
            // (`below_succ`), and else stays put: `Nat.add x n` would unfold n times, one whnf frame per successor.
            if let Node::Const(n, _) = self.node(self.head(cur)) {
                if self.env.ctor(n).is_some() {
                    if n != self.pre.nat_succ {
                        break;
                    }
                    let (_, args) = self.spine(cur);
                    if args.len() != 1 {
                        break;
                    }
                    if self.ex.look {
                        // Lean's kernel does the same with what is below, also over a variable
                        self.whnf(args[0])?;
                    }
                    if self.ex.has_fvar(args[0]) {
                        if let Some(v) = self.below_succ(args[0]) {
                            cur = v
                        }
                        break;
                    }
                }
            }
            if let Some(r2) = self.reduce_native(cur)? {
                if r2 != cur {
                    cur = r2;
                    continue;
                }
            }
            if self.native_stuck(cur)? {
                break;
            }
            if let Some(r3) = self.unfold(cur)? {
                if r3 != cur {
                    cur = r3;
                    continue;
                }
            }
            break;
        }
        self.c.whnf.insert(e, cur);
        for x in seen {
            self.c.whnf.insert(x, cur);
        }
        Ok(cur)
    }

    /// `Nat.succ t`, t with a free variable in it, as a literal: Lean's kernel brings t to its number, too, and compares
    /// or computes with that; without it an operation on `Nat.succ t` is opened and counts t down one by one. A look: what
    /// is not done within its limit, or meets a number that Lean's kernel refuses, leaves nothing behind but the memo's
    /// finished forms, and `Nat.succ t` stays as it is.
    fn below_succ(&mut self, t: ExprId) -> Option<ExprId> {
        const LOOKS: u32 = 256; // one within another: `x + n` is one more at each step, and each leaves its form in the memo
        const STEPS: u64 = 1 << 16; // for all of them together
        if self.looks == LOOKS || !self.pre.nat_ok {
            return None;
        }
        let noted = (self.ex.unknown, self.ex.refused, self.ex.refusals);
        let (max, depth, quiet) = (self.max_steps, self.depth, std::mem::replace(&mut self.ex.quiet, true));
        if self.looks == 0 {
            self.max_steps = max.min(self.steps + STEPS)
        }
        self.looks += 1;
        let v = self.native_arg(t);
        self.looks -= 1;
        (self.max_steps, self.depth, self.ex.quiet) = (max, depth, quiet);
        let done = self.ex.refusals == noted.2;
        (self.ex.unknown, self.ex.refused, self.ex.refusals) = noted;
        match v {
            Ok(Some(v)) if done => match crate::native::made(v.add(&Nat::from_u64(1))) {
                Long::Is(v) => Some(self.mk_nat(v)),
                _ => None,
            },
            _ => None,
        }
    }

    /// If the head of `e` is a constant that is a definition: its value with the levels put in, applied to the
    /// arguments (beta-reduced). None for everything else (theorems and opaques never unfold).
    pub fn unfold(&mut self, e: ExprId) -> R<Option<ExprId>> {
        self.guard()?;
        let head = self.head(e);
        let Node::Const(n, ls) = self.node(head) else { return Ok(None) };
        let v = match self.c.unfold.get(&head) {
            Some(&v) => v,
            None => {
                let (value, uparams) = match self.env.get(n) {
                    Some(d) => match &d.kind {
                        Kind::Def { value, .. } => (*value, d.uparams.clone()),
                        _ => return Ok(None),
                    },
                    None => return Ok(None),
                };
                let v = self.inst_levels(value, &uparams, ls);
                self.c.unfold.insert(head, v);
                v
            }
        };
        let (_, args) = self.spine(e);
        Ok(Some(self.beta(v, &args)))
    }

    /// A native operation (`self.pre.ops`) on literals: the arguments are brought to weak head normal form first
    /// and each must be a numeral. None if it does not apply.
    pub fn reduce_native(&mut self, e: ExprId) -> R<Option<ExprId>> {
        let head = self.head(e);
        let Node::Const(n, _) = self.node(head) else { return Ok(None) };
        let Some(&op) = self.pre.ops.get(&n) else { return Ok(None) };
        let want = match op {
            Op::Succ | Op::BytesSize => 1,
            _ => 2,
        };
        let (_, args) = self.spine(e);
        if args.len() != want {
            return Ok(None);
        }
        match op {
            // rules of ours: Lean's kernel opens the two definitions
            Op::BytesSize => {
                let v = self.beside(|k| k.whnf(args[0]))?;
                let Node::BytesLit(i) = self.node(v) else { return Ok(None) };
                let len = self.ex.bytes(i).len() as u64;
                Ok(Some(self.mk_nat(Nat::from_u64(len))))
            }
            Op::BytesGet => {
                let v = self.beside(|k| k.whnf(args[0]))?;
                let idx = self.beside(|k| k.whnf(args[1]))?;
                let Node::BytesLit(i) = self.node(v) else { return Ok(None) };
                let Some(idx) = self.nat_value(idx) else { return Ok(None) };
                let b = self.ex.bytes(i);
                let r = match idx.to_u64() {
                    Some(k) if (k as usize) < b.len() => b[k as usize] as u64,
                    _ => 0,
                };
                Ok(Some(self.mk_nat(Nat::from_u64(r))))
            }
            Op::Beq | Op::Ble => {
                let Some(a) = self.native_arg(args[0])? else { return Ok(None) };
                let Some(b) = self.native_arg(args[1])? else { return Ok(None) };
                self.look_long((a.limb_count() + b.limb_count()) as u64)?;
                let r = if op == Op::Beq { a == b } else { (*a).cmp(&b) != std::cmp::Ordering::Greater };
                Ok(Some(self.mk_bool(r)))
            }
            _ => match self.native_nat(op, &args)? {
                Some(r) => Ok(Some(self.mk_nat(r))),
                None => Ok(None),
            },
        }
    }

    /// The numeral that `a`, an argument of a native operation, reduces to: `nat_value(whnf(a))`. If `a` is a native
    /// operation itself, a big result does not become a literal: the next operation reads it once and most are never
    /// seen again (perf/gf3-matrix-product: 3.3 GB of them). They are kept in a memo of limited size, so that a shared
    /// argument is computed once.
    fn native_arg(&mut self, a: ExprId) -> R<Option<Rc<Nat>>> {
        const BIG: usize = 64; // limbs
        const KEEP: usize = 16 << 20; // limbs in the memo: 128 MB
        self.guard()?;
        if let Some(&w) = self.c.whnf.get(&a) {
            return Ok(self.nat_value(w));
        }
        if let Some(v) = self.c.big_nat.get(&a) {
            return Ok(Some(v.clone()));
        }
        if let Node::Const(n, _) = self.node(self.head(a)) {
            // `Nat.succ` is a constructor and has its own rule in `whnf`
            let op = self.pre.ops.get(&n).copied();
            if let Some(op) = op.filter(|o| !matches!(o, Op::Succ | Op::BytesSize | Op::BytesGet | Op::Beq | Op::Ble)) {
                let (_, args) = self.spine(a);
                if args.len() == 2 {
                    if let Some(v) = self.native_nat(op, &args)? {
                        if v.limb_count() < BIG {
                            let lit = self.mk_nat(v.clone());
                            self.c.whnf.insert(a, lit);
                        } else {
                            if self.c.big_nat_limbs > KEEP {
                                self.c.big_nat.clear();
                                self.c.big_nat_limbs = 0;
                            }
                            self.c.big_nat_limbs += v.limb_count();
                            self.c.big_nat.insert(a, v.clone());
                        }
                        return Ok(Some(v));
                    }
                }
            }
        }
        // no answer above: `whnf` remembers `a`, so nested operations that are stuck are not tried again and again
        let w = self.whnf(a)?;
        Ok(self.nat_value(w))
    }

    /// The number, if it is one that is computed; else it is noted that Lean's kernel refuses it. An attempt (`quietly`)
    /// ends there.
    pub(crate) fn long(&mut self, v: Long) -> R<Option<Nat>> {
        match v {
            Long::Is(v) => return Ok(Some(v)),
            Long::Refused => {}
            Long::Over => self.ex.unknown = true,
        }
        if self.ex.unsure {
            return decline("a look: a refused number where the order of Lean's kernel is not known");
        }
        self.ex.refused = true;
        self.ex.refusals += 1;
        if self.ex.quiet {
            return decline("a number that Lean's kernel refuses");
        }
        Ok(None)
    }
    /// An attempt: something is asked that Lean's kernel does not ask here. The first number on the way that it refuses
    /// ends the attempt, with None, and says nothing about the file. In an attempt within an attempt it ends both.
    pub(crate) fn quietly<T>(&mut self, f: impl FnOnce(&mut Self) -> R<T>) -> R<Option<T>> {
        let (unknown, refused, refusals) = (self.ex.unknown, self.ex.refused, self.ex.refusals);
        let (outer, depth) = (std::mem::replace(&mut self.ex.quiet, true), self.depth);
        let r = f(self);
        self.ex.quiet = outer;
        if self.ex.refusals == refusals || outer {
            return r.map(Some);
        }
        (self.ex.unknown, self.ex.refused, self.depth) = (unknown, refused, depth);
        Ok(None)
    }

    /// The audit asks something of its own: a number that Lean's kernel refuses there says nothing about the file, and one
    /// that the file has met says nothing here (`step_side` gives up behind one). What was remembered on the way goes, for
    /// the next question must meet the number again.
    #[cfg(audit)]
    pub(crate) fn aside<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let was = (self.ex.unknown, self.ex.refused, self.ex.refusals);
        (self.ex.unknown, self.ex.refused) = (false, false);
        let r = f(self);
        if self.ex.refusals != was.2 {
            self.en.ask.long[!self.en.ask.on as usize] += 1;
            self.c.clear()
        }
        (self.ex.unknown, self.ex.refused, self.ex.refusals) = was;
        r
    }

    /// The result of a native operation with a number for an answer. None if an argument is not a numeral.
    fn native_nat(&mut self, op: Op, args: &[ExprId]) -> R<Option<Rc<Nat>>> {
        if op == Op::Succ {
            let v = self.native_arg(args[0])?;
            let Some(v) = v else { return Ok(None) };
            self.look_long(v.limb_count() as u64)?;
            let v = self.long(crate::native::made(v.add(&Nat::from_u64(1))))?;
            if v.is_none() {
                // it would stay as a successor, and what is asked of it would be computed step by step
                return decline("a successor too long for Lean's kernel");
            }
            return Ok(v.map(Rc::new));
        }
        // the second is not asked for when the first is no number, as in Lean's kernel
        let Some(a) = self.native_arg(args[0])? else { return Ok(None) };
        let Some(b) = self.native_arg(args[1])? else { return Ok(None) };
        self.look_words(op, &a, &b)?;
        let r = match op {
            Op::Add | Op::Mul | Op::ShiftLeft | Op::Pow => {
                let v = match op {
                    Op::Add => crate::native::made(a.add(&b)),
                    Op::Mul => crate::native::mul(&a, &b),
                    Op::Pow => crate::native::pow(&a, &b),
                    _ => crate::native::shl(&a, &b),
                };
                return Ok(self.long(v)?.map(Rc::new));
            }
            Op::Sub => a.sub(&b),
            Op::Div => a.div_mod(&b).0,
            Op::Mod => a.div_mod(&b).1,
            Op::Gcd => a.gcd(&b),
            Op::Land => a.and(&b),
            Op::Lor => a.or(&b),
            Op::Xor => a.xor(&b),
            Op::ShiftRight => match b.to_u64() {
                Some(s) if s < a.bits() => a.shr(s),
                _ => Nat::from_u64(0),
            },
            Op::Succ | Op::Beq | Op::Ble | Op::BytesSize | Op::BytesGet => unreachable!(),
        };
        Ok(Some(Rc::new(r)))
    }

    /// One step for the recursor or quotient constant `head` applied to `args`, if the major premise allows it. The
    /// result is a term and the arguments it is applied to.
    pub(crate) fn reduce_rec(&mut self, head: ExprId, args: &[ExprId], cheap: bool) -> R<Option<(ExprId, Vec<ExprId>)>> {
        self.guard()?;
        // Lean's kernel leaves only fields unread where it is quick: what a recursor takes apart it always reduces in full
        let cheap = cheap && !self.ex.look;
        let Node::Const(n, ls) = self.node(head) else { return Ok(None) };
        let kind = match self.env.get(n).map(|d| &d.kind) {
            Some(Kind::Rec(_)) => 1u8,
            Some(Kind::Quot(QuotKind::Lift)) => 2,
            Some(Kind::Quot(QuotKind::Ind)) => 3,
            _ => 0,
        };
        if kind == 2 {
            if args.len() < 6 {
                return Ok(None);
            }
            let q = args[5];
            let q2 = if cheap { self.whnf_core(q, true)? } else { self.whnf(q)? };
            let Some(a) = self.quot_mk_arg(q2)? else { return Ok(None) };
            let f = args[3];
            let mut all = vec![a];
            all.extend_from_slice(&args[6..]);
            return Ok(Some((f, all)));
        }
        if kind == 3 {
            if args.len() < 5 {
                return Ok(None);
            }
            let q = args[4];
            let q2 = self.beside(|k| if cheap { k.whnf_core(q, true) } else { k.whnf(q) })?;
            let Some(a) = self.quot_mk_arg(q2)? else { return Ok(None) };
            let h = args[3];
            let mut all = vec![a];
            all.extend_from_slice(&args[5..]);
            return Ok(Some((h, all)));
        }
        if kind != 1 {
            return Ok(None);
        }
        let (num_params, num_motives, num_minors, num_indices, k, major_name, has_rules) = {
            let d = self.env.get(n).unwrap();
            let Kind::Rec(r) = &d.kind else { unreachable!() };
            (
                r.num_params as usize,
                r.num_motives as usize,
                r.num_minors as usize,
                r.num_indices as usize,
                r.k,
                r.major,
                !r.rules.is_empty(),
            )
        };
        if !has_rules {
            return Ok(None);
        }
        let mi = num_params + num_motives + num_minors + num_indices;
        if args.len() <= mi {
            return Ok(None);
        }
        let (has_eta, k_ctor, k_nparams, sort) = match self.env.induct(major_name) {
            Some(ind) => (ind.flags.has_eta, ind.ctors.first().copied(), ind.num_params as usize, ind.level),
            None => (false, None, 0, 0),
        };
        let mut major = args[mi];
        // a closed `Nat.succ x` is taken apart below as it is; Lean's kernel computes it first
        if let Node::App(f, x) = self.node(major) {
            if self.node(f) == Node::Const(self.pre.nat_succ, 0) && self.pre.nat_ok && (self.ex.look || !self.ex.has_fvar(x)) {
                major = self.whnf(major)?;
            }
        }
        if let Some(c) = self.lit_to_ctor(major)? {
            major = c;
        }
        let mut found = self.ctor_app_fields(major, major_name)?;
        if found.is_none() && k {
            let ty = self.beside(|k| k.infer(major, false).and_then(|t| k.whnf(t)))?;
            let mut nm = None;
            if let Node::Const(iname, ils) = self.node(self.head(ty)) {
                if iname == major_name {
                    if let Some(ctor) = k_ctor {
                        let (_, targs) = self.spine(ty);
                        if targs.len() >= k_nparams {
                            let c = self.mk_const(ctor, ils);
                            let m = self.mk_apps(c, &targs[..k_nparams]);
                            if self.beside(|k| k.infer(m, false).and_then(|t| k.def_eq(t, ty)))? {
                                nm = Some(m);
                            }
                        }
                    }
                }
            }
            match nm {
                Some(m) => {
                    major = m;
                    found = self.ctor_app_fields(major, major_name)?;
                }
                None => return Ok(None),
            }
        }
        // (a type whose level is zero for no levels at all is never a proposition: nothing to infer then)
        if found.is_none() && has_eta && !self.lv.is_never_zero(sort) {
            let ty = self.beside(|k| k.infer(major, false).and_then(|t| k.whnf(t)))?;
            if self.beside(|k| k.is_prop(ty))? {
                if let Some(m) = self.beside(|k| k.eta_struct(major, ty))? {
                    major = m;
                    found = self.ctor_app_fields(major, major_name)?;
                }
            }
        }
        if found.is_none() {
            let m2 = if cheap { self.whnf_core(major, true)? } else { self.whnf(major)? };
            let mut m3 = m2;
            if let Some(c) = self.lit_to_ctor(m3)? {
                m3 = c;
            }
            found = self.ctor_app_fields(m3, major_name)?;
            if found.is_none() && has_eta {
                if let Some(m) = self.beside(|k| k.infer(m3, false).and_then(|t| k.whnf(t)).and_then(|t| k.eta_struct(m3, t)))? {
                    found = self.ctor_app_fields(m, major_name)?;
                }
            }
        }
        let Some((ctor_name, fields)) = found else { return Ok(None) };
        let rkey = (head, ctor_name);
        let rhs = match self.c.rec_rhs.get(&rkey) {
            Some(&r) => r,
            None => {
                let (rhs, uparams) = {
                    let d = self.env.get(n).unwrap();
                    let Kind::Rec(r) = &d.kind else { unreachable!() };
                    let Some(rule) = r.rules.iter().find(|ru| ru.ctor == ctor_name) else { return Ok(None) };
                    (rule.rhs, d.uparams.clone())
                };
                let r = self.inst_levels(rhs, &uparams, ls);
                self.c.rec_rhs.insert(rkey, r);
                r
            }
        };
        let params = &args[..num_params];
        let motives = &args[num_params..num_params + num_motives];
        let minors = &args[num_params + num_motives..num_params + num_motives + num_minors];
        let extra = &args[mi + 1..];
        let mut all: Vec<ExprId> =
            Vec::with_capacity(params.len() + motives.len() + minors.len() + fields.len() + extra.len());
        all.extend_from_slice(params);
        all.extend_from_slice(motives);
        all.extend_from_slice(minors);
        all.extend_from_slice(&fields);
        all.extend_from_slice(extra);
        Ok(Some((rhs, all)))
    }

    /// `Proj(s, i, x)`, where `x` is already reduced: the field if `x` is a constructor application or a literal.
    pub fn reduce_proj(&mut self, i: u32, x: ExprId) -> R<Option<ExprId>> {
        self.guard()?;
        match self.node(x) {
            Node::StrLit(idx) => {
                if i == 0 {
                    let s = self.ex.str(idx).to_owned();
                    Ok(Some(self.mk_bytes(s.as_bytes())))
                } else {
                    Ok(None)
                }
            }
            Node::BytesLit(idx) => {
                if i == 0 {
                    let b = self.ex.bytes(idx).to_vec();
                    Ok(Some(self.bytes_to_array(&b)?))
                } else {
                    Ok(None)
                }
            }
            _ => {
                let (h, args) = self.spine(x);
                let Node::Const(cn, _) = self.node(h) else { return Ok(None) };
                let Some(c) = self.env.ctor(cn) else { return Ok(None) };
                let np = c.num_params as usize;
                let nf = c.num_fields as usize;
                if args.len() != np + nf {
                    return Ok(None);
                }
                if (i as usize) >= nf {
                    return Ok(None);
                }
                Ok(Some(args[np + i as usize]))
            }
        }
    }

    /// `0` is `Nat.zero`, a literal n+1 is `Nat.succ n`; a string or byte array literal is its constructor applied to
    /// projections of the literal. None if `e` is not a literal.
    pub fn lit_to_ctor(&mut self, e: ExprId) -> R<Option<ExprId>> {
        self.guard()?;
        match self.node(e) {
            Node::NatLit(idx) => {
                if !self.pre.nat_ok {
                    return Ok(None);
                }
                let n = self.ex.natval(idx);
                if n.is_zero() {
                    Ok(Some(self.mk_const(self.pre.nat_zero, 0)))
                } else {
                    let pred = n.sub(&Nat::from_u64(1));
                    let p = self.mk_nat(pred);
                    let s = self.mk_const(self.pre.nat_succ, 0);
                    Ok(Some(self.mk_app(s, p)))
                }
            }
            Node::StrLit(_) => {
                if !self.pre.string_ok {
                    return Ok(None);
                }
                let p0 = self.mk_proj(self.pre.string, 0, e);
                let p1 = self.mk_proj(self.pre.string, 1, e);
                let mk = self.mk_const(self.pre.string_mk, 0);
                Ok(Some(self.mk_apps(mk, &[p0, p1])))
            }
            Node::BytesLit(_) => {
                if !self.pre.bytes_ok {
                    return Ok(None);
                }
                let p0 = self.mk_proj(self.pre.byte_array, 0, e);
                let mk = self.mk_const(self.pre.byte_array_mk, 0);
                Ok(Some(self.mk_app(mk, p0)))
            }
            _ => Ok(None),
        }
    }

    /// `e : I params` for a type `I` with `hasEta`: the constructor applied to `params` and the projections of `e`.
    /// `ty` is the type of `e` in weak head normal form. None if `I` has no eta.
    pub fn eta_struct(&mut self, e: ExprId, ty: ExprId) -> R<Option<ExprId>> {
        self.guard()?;
        let (h, args) = self.spine(ty);
        let Node::Const(iname, ils) = self.node(h) else { return Ok(None) };
        let (nparams, ctor, nfields) = match self.env.induct(iname) {
            Some(ind) if ind.flags.has_eta => {
                let Some(&ctor) = ind.ctors.first() else { return Ok(None) };
                let nf = match self.env.ctor(ctor) {
                    Some(c) => c.num_fields,
                    None => return Ok(None),
                };
                (ind.num_params as usize, ctor, nf)
            }
            _ => return Ok(None),
        };
        if args.len() != nparams {
            return Ok(None);
        }
        let c = self.mk_const(ctor, ils);
        let mut all = args;
        for i in 0..nfields {
            self.guard()?;
            let p = self.mk_proj(iname, i, e);
            all.push(p);
        }
        Ok(Some(self.mk_apps(c, &all)))
    }

    /// If `e` is a constructor application of inductive `ind` with exactly `num_params + num_fields` arguments,
    /// return the constructor and its fields.
    fn ctor_app_fields(&mut self, e: ExprId, ind: NameId) -> R<Option<(NameId, Vec<ExprId>)>> {
        self.guard()?;
        let (h, args) = self.spine(e);
        let Node::Const(cn, _) = self.node(h) else { return Ok(None) };
        let Some(c) = self.env.ctor(cn) else { return Ok(None) };
        if c.induct != ind {
            return Ok(None);
        }
        let np = c.num_params as usize;
        let nf = c.num_fields as usize;
        if args.len() != np + nf {
            return Ok(None);
        }
        Ok(Some((cn, args[np..].to_vec())))
    }

    /// If `e` is `Quot.mk α r a`, return `a`.
    fn quot_mk_arg(&mut self, e: ExprId) -> R<Option<ExprId>> {
        self.guard()?;
        let (h, args) = self.spine(e);
        let Node::Const(n, _) = self.node(h) else { return Ok(None) };
        if !matches!(self.env.get(n).map(|d| &d.kind), Some(Kind::Quot(QuotKind::Mk))) {
            return Ok(None);
        }
        if args.len() != 3 {
            return Ok(None);
        }
        Ok(Some(args[2]))
    }

    fn is_nat_value(&self, e: ExprId) -> bool {
        match self.node(e) {
            Node::NatLit(_) => true,
            Node::Const(n, ls) => n == self.pre.nat_zero && ls == 0,
            _ => false,
        }
    }

    /// The numeral of a term already in weak head normal form: a literal, or a chain of `Nat.succ` over one.
    /// Gives up at once when what lies under the successors is not a literal (no reduction is attempted here).
    pub(crate) fn nat_value(&self, mut e: ExprId) -> Option<Rc<Nat>> {
        let mut extra = 0u64;
        loop {
            match self.node(e) {
                Node::NatLit(i) => {
                    let n = self.ex.natval(i);
                    return Some(if extra == 0 { n.clone() } else { Rc::new(n.add(&Nat::from_u64(extra))) });
                }
                Node::Const(n, ls) if n == self.pre.nat_zero && ls == 0 => {
                    return Some(Rc::new(Nat::from_u64(extra)));
                }
                Node::App(f, x) => {
                    if let Node::Const(n, ls) = self.node(f) {
                        if n == self.pre.nat_succ && ls == 0 {
                            extra += 1;
                            e = x;
                            continue;
                        }
                    }
                    return None;
                }
                _ => return None,
            }
        }
    }

    fn mk_bool(&mut self, b: bool) -> ExprId {
        let n = if b { self.pre.bool_true } else { self.pre.bool_false };
        self.mk_const(n, 0)
    }

    /// A native operation whose arguments are all Nat values but which gave no answer (a huge exponent or shift
    /// count): it is stuck, not unfolded.
    fn native_stuck(&mut self, e: ExprId) -> R<bool> {
        let h = self.head(e);
        let Node::Const(n, _) = self.node(h) else { return Ok(false) };
        let Some(&op) = self.pre.ops.get(&n) else { return Ok(false) };
        if matches!(op, Op::BytesSize | Op::BytesGet) {
            return Ok(false);
        }
        let (_, args) = self.spine(e);
        let want = match op {
            Op::Succ => 1,
            _ => 2,
        };
        if args.len() != want {
            return Ok(false);
        }
        for &a in &args {
            self.guard()?;
            if let Node::FVar(_, _, v) = self.node(a) {
                if v != NONE {
                    return Ok(false);
                }
            }
            let a = self.whnf(a)?;
            if !self.is_nat_value(a) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn bytes_to_array(&mut self, b: &[u8]) -> R<ExprId> {
        self.guard()?;
        let l0 = self.lv.mk_list(&[0]);
        let uint8 = self.mk_const(self.pre.uint8, 0);
        let nil = self.mk_const(self.pre.list_nil, l0);
        let mut list = self.mk_app(nil, uint8);
        for &byte in b.iter().rev() {
            self.guard()?;
            let n = self.mk_nat(Nat::from_u64(byte as u64));
            let uof = self.mk_const(self.pre.uint8_of_nat, 0);
            let u = self.mk_app(uof, n);
            let cons = self.mk_const(self.pre.list_cons, l0);
            list = self.mk_apps(cons, &[uint8, u, list]);
        }
        let arr_mk = self.mk_const(self.pre.array_mk, l0);
        Ok(self.mk_apps(arr_mk, &[uint8, list]))
    }
}
