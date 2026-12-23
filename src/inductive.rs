//! Inductive types: the check of a block, and the recursors derived from it.
use crate::env::*;
use crate::heap::Node;
use crate::kernel::*;
use crate::level::LNode;

/// A block as the file states it. Nothing in it is trusted.
#[derive(Clone, Debug)]
pub struct TypeIn {
    pub name: NameId,
    pub uparams: Vec<NameId>,
    pub ty: ExprId,
    pub num_params: u32,
    pub num_indices: u32,
    pub num_nested: u32,
    pub ctors: Vec<NameId>,
    pub all: Vec<NameId>,
    pub is_rec: bool,
    /// None: a file of format 3.1.0, which has no flags; they are then derived (KERNEL.md)
    pub flags: Option<Flags>,
}
#[derive(Clone, Debug)]
pub struct CtorIn {
    pub name: NameId,
    pub uparams: Vec<NameId>,
    pub ty: ExprId,
    pub induct: NameId,
    pub cidx: u32,
    pub num_params: u32,
    pub num_fields: u32,
}
#[derive(Clone, Debug)]
pub struct RecIn {
    pub name: NameId,
    pub uparams: Vec<NameId>,
    pub ty: ExprId,
    pub all: Vec<NameId>,
    pub num_params: u32,
    pub num_indices: u32,
    pub num_motives: u32,
    pub num_minors: u32,
    pub k: bool,
    pub rules: Vec<Rule>,
}
#[derive(Clone, Debug, Default)]
pub struct Block {
    pub types: Vec<TypeIn>,
    pub ctors: Vec<CtorIn>,
    pub recs: Vec<RecIn>,
}

#[derive(Clone)]
struct RecField {
    target: usize,
    /// free variables for the field's own Pi arguments (kept open while the block is derived)
    arg_vars: Vec<ExprId>,
    /// indices of the recursive occurrence, over pvars, field vars and arg_vars
    indices: Vec<ExprId>,
}

#[derive(Clone)]
struct FieldDesc {
    var: ExprId,
    /// the domain as it is written, parameters and earlier fields put in. Nested types are looked for in this one: `K
    /// Nat (List S)` with `K a b := a` makes an auxiliary type, although the field is a Nat
    raw: ExprId,
    /// the same as the kernel spells it in a recursor's type (`reduce_domain`)
    ty: ExprId,
    sort: Option<LevelId>,
    rec: Option<RecField>,
}

#[derive(Clone)]
struct CtorDesc {
    name: NameId,
    closed_ty: ExprId,
    ctor_levels: LevelsId,
    /// pvars for a main constructor, the occurrence's parameter arguments for an auxiliary one
    prefix_args: Vec<ExprId>,
    fields: Vec<FieldDesc>,
    result_indices: Vec<ExprId>,
    num_fields: u32,
}

#[derive(Clone)]
struct TypeDesc {
    name: NameId,
    is_aux: bool,
    /// main: Const(I, block levels); auxiliary: C' applied to the occurrence's parameter arguments
    head: ExprId,
    /// pvars for a main type, empty for an auxiliary one
    app_prefix: Vec<ExprId>,
    num_indices: u32,
    level: LevelId,
    /// the type's type after its parameters are put in: over pvars, `forall indices, Sort level`
    body_after_params: ExprId,
    ctors: Vec<CtorDesc>,
    major: NameId,
    flags: Flags,
    main_idx: Option<usize>,
    type_ty: ExprId,
}

struct IndCtx {
    uparams: Vec<NameId>,
    num_params: u32,
    pvars: Vec<ExprId>,
    ptypes: Vec<ExprId>,
    block_names: Vec<NameId>,
    block_set: IdSet<NameId>,
    block_levels: LevelsId,
    types: Vec<TypeDesc>,
    aux_keys: IdMap<ExprId, Vec<usize>>,
    /// breadth-first worklist for nested occurrences: (aux type index, container type, num params,
    /// parameter arguments, levels)
    aux_queue: Vec<(usize, NameId, usize, Vec<ExprId>, LevelsId)>,
    /// what `scan_nested_expr` has been through: the scan of a node depends on the node, the block and its parameters
    /// alone
    scanned: IdSet<ExprId>,
    has_flags: bool,
    main_ctors_in: Vec<CtorIn>,
}

/// Every field has its sort before anybody asks for it: one without must not count as a proof.
fn sort_of(f: &FieldDesc) -> LevelId {
    f.sort.unwrap_or_else(|| crate::heap::limit("a field of a constructor without a sort"))
}

impl Kernel {
    fn dump_expr(&self, e: ExprId, d: usize) -> String {
        if d > 60 {
            return "...".into();
        }
        match self.node(e) {
            Node::BVar(i) => format!("#{}", i),
            Node::FVar(i, _, _) => format!("?{}", i),
            Node::Sort(l) => format!("Sort({:?})", self.lv.get(l)),
            Node::Const(n, ls) => format!("{}{:?}", self.nm.show(n), self.lv.list(ls)),
            Node::App(a, b) => format!("({} {})", self.dump_expr(a, d + 1), self.dump_expr(b, d + 1)),
            Node::Lam(a, b) => format!("(fun {} => {})", self.dump_expr(a, d + 1), self.dump_expr(b, d + 1)),
            Node::Pi(a, b) => format!("(Pi {} => {})", self.dump_expr(a, d + 1), self.dump_expr(b, d + 1)),
            Node::Let(a, v, b) => format!(
                "(let {} := {}; {})",
                self.dump_expr(a, d + 1),
                self.dump_expr(v, d + 1),
                self.dump_expr(b, d + 1)
            ),
            Node::Proj(s, i, x) => format!("(proj {} {} {})", self.nm.show(s), i, self.dump_expr(x, d + 1)),
            Node::NatLit(_) => "nat".into(),
            Node::StrLit(_) => "str".into(),
            Node::BytesLit(_) => "bytes".into(),
        }
    }

    fn fvar_ty(&self, v: ExprId) -> ExprId {
        match self.node(v) {
            Node::FVar(_, ty, _) => ty,
            _ => unreachable!("not a free variable"),
        }
    }

    /// Syntactic occurrence of a constant of the block in `e` (free variables' types do not count).
    fn mentions_block(&self, e: ExprId, block: &IdSet<NameId>) -> bool {
        let mut stack = vec![e];
        let mut seen: IdSet<ExprId> = IdSet::default();
        while let Some(x) = stack.pop() {
            if !seen.insert(x) {
                continue;
            }
            match self.node(x) {
                Node::Const(n, _) => {
                    if block.contains(&n) {
                        return true;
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
                Node::Proj(_, _, y) => stack.push(y),
                _ => {}
            }
        }
        false
    }

    /// A free variable that is no parameter of the block occurs in e.
    fn other_variable(&self, e: ExprId, params: &[ExprId]) -> bool {
        let mut stack = vec![e];
        let mut seen: IdSet<ExprId> = IdSet::default();
        while let Some(x) = stack.pop() {
            if !seen.insert(x) {
                continue;
            }
            match self.node(x) {
                Node::FVar(..) => {
                    if !params.contains(&x) {
                        return true;
                    }
                }
                Node::App(a, b) | Node::Lam(a, b) | Node::Pi(a, b) => {
                    stack.push(a);
                    stack.push(b);
                }
                Node::Let(a, v, b) => {
                    stack.push(a);
                    stack.push(v);
                    stack.push(b);
                }
                Node::Proj(_, _, y) => stack.push(y),
                _ => {}
            }
        }
        false
    }

    fn peel_pi_manifest(&mut self, ty: ExprId) -> R<(ExprId, ExprId)> {
        match self.node(ty) {
            Node::Pi(a, b) => Ok((a, b)),
            _ => reject("expected a function type"),
        }
    }

    /// The binder of a parameter in the type of an inductive type. One that only reduction shows: no answer.
    fn peel_pi_param(&mut self, ty: ExprId) -> R<(ExprId, ExprId)> {
        if let Node::Pi(a, b) = self.node(ty) {
            return Ok((a, b));
        }
        self.peel_pi_whnf(ty)?;
        decline("a parameter of an inductive type that only reduction shows")
    }

    /// A Pi, reducing the type only when no Pi is manifest.
    fn peel_pi_whnf(&mut self, ty: ExprId) -> R<(ExprId, ExprId)> {
        if let Node::Pi(a, b) = self.node(ty) {
            return Ok((a, b));
        }
        let w = self.whnf(ty)?;
        match self.node(w) {
            Node::Pi(a, b) => Ok((a, b)),
            _ => reject("expected a function type"),
        }
    }

    /// The reduction the kernel applies to the domains it spells in a recursor type: definitions whose
    /// value is a lambda returning one of its arguments are unfolded; nothing else is reduced.
    fn reduce_domain(&mut self, e: ExprId, check_fvars: bool) -> R<ExprId> {
        let mut cur = e;
        loop {
            self.guard()?;
            let (head, args) = self.spine(cur);
            if args.is_empty() {
                break;
            }
            let Node::Const(n, ls) = self.node(head) else { break };
            let (value, uparams, ok, is_abbrev) = match self.env.get(n) {
                Some(d) => match &d.kind {
                    Kind::Def { value, hint } => {
                        (*value, d.uparams.clone(), !matches!(hint, Hint::Opaque), matches!(hint, Hint::Abbrev))
                    }
                    _ => (0, Vec::new(), false, false),
                },
                None => (0, Vec::new(), false, false),
            };
            if !ok {
                break;
            }
            if check_fvars && !is_abbrev && self.ex.has_fvar(cur) {
                break;
            }
            let v = self.inst_levels(value, &uparams, ls);
            let mut body = v;
            let mut nlam = 0usize;
            while let Node::Lam(_, b) = self.node(body) {
                body = b;
                nlam += 1;
            }
            if nlam == 0 || !matches!(self.node(body), Node::BVar(_)) {
                break;
            }
            let r = self.beta(v, &args);
            if r == cur {
                break;
            }
            cur = r;
        }
        Ok(cur)
    }

    fn type_applied(&mut self, td: &TypeDesc, index_vars: &[ExprId]) -> ExprId {
        let mut args = td.app_prefix.clone();
        args.extend_from_slice(index_vars);
        self.mk_apps(td.head, &args)
    }

    /// Peel the parameters and fields of a constructor type (manifest Pis only) and check its result.
    fn parse_ctor(
        &mut self,
        ctx: &mut IndCtx,
        closed_ty: ExprId,
        ctor_name: NameId,
        ctor_levels: LevelsId,
        prefix_args: &[ExprId],
        expected_head: ExprId,
        num_indices: u32,
        num_fields: u32,
    ) -> R<CtorDesc> {
        let mut cur = closed_ty;
        for i in 0..ctx.num_params as usize {
            let (dom, body) = self.peel_pi_manifest(cur)?;
            if !self.def_eq(dom, ctx.ptypes[i])? {
                return reject("constructor parameter type does not match the block's parameter");
            }
            cur = self.instantiate(body, ctx.pvars[i]);
        }
        let mut fields = Vec::with_capacity(num_fields as usize);
        for _ in 0..num_fields {
            let (dom, body) = self.peel_pi_manifest(cur)?;
            let raw = dom;
            let dom = self.reduce_domain(dom, true)?;
            let fv = self.open(dom);
            cur = self.instantiate(body, fv);
            fields.push(FieldDesc { var: fv, raw, ty: dom, sort: None, rec: None });
        }
        let (h, args) = self.spine(cur);
        let (eh, eargs) = self.spine(expected_head);
        if !self.same_term(h, eh) || args.len() != eargs.len() + num_indices as usize {
            return reject("constructor result is not the inductive type applied to its parameters and indices");
        }
        if !self.same_terms(&args[..eargs.len()], &eargs) {
            return reject("constructor result does not have the parameters themselves in place");
        }
        let result_indices: Vec<ExprId> = args[eargs.len()..].to_vec();
        for &ix in &result_indices {
            if self.mentions_block(ix, &ctx.block_set) {
                return reject("a type of the block occurs inside the indices of a constructor result");
            }
        }
        Ok(CtorDesc {
            name: ctor_name,
            closed_ty,
            ctor_levels,
            prefix_args: prefix_args.to_vec(),
            fields,
            result_indices,
            num_fields,
        })
    }

    /// Create the auxiliary types for one nested occurrence `C args` (one per type of C's mutual block).
    fn ensure_aux(&mut self, ctx: &mut IndCtx, occ_head: ExprId, occ_levels: LevelsId, args: &[ExprId]) -> R<()> {
        let Node::Const(cn, _) = self.node(occ_head) else {
            return reject("nested occurrence head is not a constant");
        };
        let (c_num_params, c_all) = match self.env.induct(cn) {
            Some(ind) => (ind.num_params as usize, ind.all.clone()),
            None => return reject("nested occurrence of a non-inductive type"),
        };
        if args.len() < c_num_params {
            return reject("nested occurrence without all its parameters");
        }
        let param_args: Vec<ExprId> = args[..c_num_params].to_vec();
        let cst = self.mk_const(cn, occ_levels);
        let head_expr = self.mk_apps(cst, &param_args);
        let key = self.abstract_fvars(head_expr, &ctx.pvars);
        let key = self.canon(key, &mut IdMap::default());
        if ctx.aux_keys.contains_key(&key) {
            return Ok(());
        }
        // phase 1: create the auxiliary types for every type of C's mutual block
        let mut new_indices: Vec<usize> = Vec::new();
        for &cprime in &c_all {
            let (cprime_ty, cprime_uparams, cprime_num_indices) = {
                let d = match self.env.get(cprime) {
                    Some(d) => d,
                    None => return reject("missing type in the container's mutual block"),
                };
                let ind = match &d.kind {
                    Kind::Induct(i) => i,
                    _ => return reject("container mutual block member is not inductive"),
                };
                (d.ty, d.uparams.clone(), ind.num_indices)
            };
            let mut body = self.inst_levels(cprime_ty, &cprime_uparams, occ_levels);
            for _ in 0..c_num_params {
                let (_, b) = self.peel_pi_whnf(body)?;
                body = b;
            }
            body = self.instantiate_rev(body, &param_args);
            let mut cur = body;
            let mut ivs = Vec::new();
            for _ in 0..cprime_num_indices {
                let (dom, b) = self.peel_pi_whnf(cur)?;
                let iv = self.open(dom);
                ivs.push(iv);
                cur = self.instantiate(b, iv);
            }
            let l = self.ensure_sort(cur)?;
            let mut all_vars = ctx.pvars.clone();
            all_vars.extend_from_slice(&ivs);
            let sort_l = self.mk_sort(l);
            let aux_ty = self.bind(&all_vars, sort_l, true);
            self.close(ivs.len() as u32);
            self.check_closed_and_known(aux_ty, &ctx.uparams)?;
            // the block's constructors are not declared yet (`add_inductive`)
            let saved_names = ctx.block_names.clone();
            for &n in &saved_names {
                self.env.remove(n);
            }
            let tt = self.infer(aux_ty, true)?;
            let es = self.ensure_sort(tt);
            // re-add the main types
            for i in 0..saved_names.len() {
                let td = &ctx.types[i];
                let ind = Induct {
                    flags: td.flags,
                    num_params: ctx.num_params,
                    num_indices: td.num_indices,
                    ctors: td.ctors.iter().map(|c| c.name).collect(),
                    all: ctx.block_names.clone(),
                    num_nested: 0,
                    level: td.level,
                };
                let ty = td.type_ty;
                let up = ctx.uparams.clone();
                self.add_decl(Decl { name: saved_names[i], uparams: up, ty, kind: Kind::Induct(Box::new(ind)) })?;
            }
            es?;
            if !self.lv.eq(l, ctx.types[0].level) {
                return reject("an auxiliary type lives in a different universe");
            }
            let cst = self.mk_const(cprime, occ_levels);
            let head = self.mk_apps(cst, &param_args);
            let hkey = self.abstract_fvars(head, &ctx.pvars);
            let hkey = self.canon(hkey, &mut IdMap::default());
            let idx = ctx.types.len();
            ctx.types.push(TypeDesc {
                name: cprime,
                is_aux: true,
                head,
                app_prefix: Vec::new(),
                num_indices: cprime_num_indices,
                level: l,
                body_after_params: body,
                ctors: Vec::new(),
                major: cprime,
                flags: Flags::default(),
                main_idx: None,
                type_ty: 0,
            });
            new_indices.push(idx);
            ctx.aux_keys.insert(hkey, vec![idx]);
        }
        ctx.aux_keys.insert(key, new_indices.clone());
        for (pos, &idx) in new_indices.iter().enumerate() {
            ctx.aux_queue.push((idx, c_all[pos], c_num_params, param_args.clone(), occ_levels));
        }
        Ok(())
    }

    /// Breadth-first: parse the constructors of the queued auxiliary types and scan their fields.
    fn process_aux_queue(&mut self, ctx: &mut IndCtx) -> R<()> {
        let mut qi = 0usize;
        while qi < ctx.aux_queue.len() {
            let (idx, cprime, c_num_params, param_args, occ_levels) = ctx.aux_queue[qi].clone();
            qi += 1;
            let cprime_ctors = match self.env.induct(cprime) {
                Some(ind) => ind.ctors.clone(),
                None => return reject("missing container type"),
            };
            let head = ctx.types[idx].head;
            let cprime_num_indices = ctx.types[idx].num_indices;
            for &ctor_name in &cprime_ctors {
                let (ctor_ty, ctor_uparams, ctor_num_fields) = {
                    let d = match self.env.get(ctor_name) {
                        Some(d) => d,
                        None => return reject("missing container constructor"),
                    };
                    let ct = match &d.kind {
                        Kind::Ctor(ct) => ct,
                        _ => return reject("container constructor is not a constructor"),
                    };
                    (d.ty, d.uparams.clone(), ct.num_fields)
                };
                let mut ty1 = self.inst_levels(ctor_ty, &ctor_uparams, occ_levels);
                for _ in 0..c_num_params {
                    let (_, b) = self.peel_pi_manifest(ty1)?;
                    ty1 = b;
                }
                ty1 = self.instantiate_rev(ty1, &param_args);
                let closed = self.bind(&ctx.pvars, ty1, true);
                let cd = self.parse_ctor(
                    ctx,
                    closed,
                    ctor_name,
                    occ_levels,
                    &param_args,
                    head,
                    cprime_num_indices,
                    ctor_num_fields,
                )?;
                for f in &cd.fields {
                    self.scan_nested_expr(ctx, f.raw)?;
                }
                ctx.types[idx].ctors.push(cd);
            }
        }
        Ok(())
    }

    fn scan_nested_expr(&mut self, ctx: &mut IndCtx, e: ExprId) -> R<()> {
        self.guard()?;
        // once: a field whose parts are shared is small as a graph and may be 2^k as a tree
        if !ctx.scanned.insert(e) {
            return Ok(());
        }
        match self.node(e) {
            Node::App(..) => {
                let (head, args) = self.spine(e);
                let mut nested = false;
                if let Node::Const(cn, ls) = self.node(head) {
                    if !ctx.block_set.contains(&cn) {
                        if let Some(ind) = self.env.induct(cn) {
                            let np = ind.num_params as usize;
                            // the parameters are enough: `Vector S` without its length is an occurrence too
                            if args.len() >= np {
                                let mut mentions = false;
                                for a in &args[..np] {
                                    if self.mentions_block(*a, &ctx.block_set) {
                                        mentions = true;
                                        break;
                                    }
                                }
                                if mentions {
                                    for a in &args[..np] {
                                        if self.ex.loose(*a) != 0 {
                                            return reject(
                                                "a variable bound inside the field occurs in the parameters of a nested occurrence",
                                            );
                                        }
                                        if self.other_variable(*a, &ctx.pvars) {
                                            return reject(
                                                "an earlier field occurs in the parameters of a nested occurrence",
                                            );
                                        }
                                    }
                                    // A container can be phantom, in which case scanning its constructors
                                    // will never revisit a direct recursive argument. Check its parameter
                                    // prefix here with the same relation as a direct recursive field.
                                    let n = ctx.pvars.len();
                                    if n != 0 {
                                        for &arg in &args[..np] {
                                            let (h, xs) = self.spine(arg);
                                            if let Node::Const(name, _) = self.node(h) {
                                                if ctx.block_set.contains(&name)
                                                    && (xs.len() < n || !self.same_terms(&xs[..n], &ctx.pvars))
                                                {
                                                    return reject("nonuniform parameter in nested recursive argument");
                                                }
                                            }
                                        }
                                    }
                                    self.ensure_aux(ctx, head, ls, &args)?;
                                    nested = true;
                                }
                            }
                        }
                    }
                }
                if !matches!(self.node(head), Node::Const(..)) {
                    self.scan_nested_expr(ctx, head)?;
                }
                // The arguments of a nested occurrence are scanned when its auxiliary type's
                // constructors are processed (breadth-first), not here.
                if !nested {
                    for a in args {
                        self.scan_nested_expr(ctx, a)?;
                    }
                }
            }
            Node::Lam(a, b) | Node::Pi(a, b) => {
                self.scan_nested_expr(ctx, a)?;
                self.scan_nested_expr(ctx, b)?;
            }
            Node::Let(a, v, b) => {
                self.scan_nested_expr(ctx, a)?;
                self.scan_nested_expr(ctx, v)?;
                self.scan_nested_expr(ctx, b)?;
            }
            Node::Proj(_, _, x) => self.scan_nested_expr(ctx, x)?,
            _ => {}
        }
        Ok(())
    }

    fn build_motive_ty(&mut self, ctx: &mut IndCtx, j: usize, elim: LevelId) -> R<ExprId> {
        let mut cur = ctx.types[j].body_after_params;
        let num_indices = ctx.types[j].num_indices;
        let mut ivs = Vec::with_capacity(num_indices as usize);
        for _ in 0..num_indices {
            let (dom, body) = self.peel_pi_whnf(cur)?;
            let iv = self.open(dom);
            ivs.push(iv);
            cur = self.instantiate(body, iv);
        }
        let major_ty = self.type_applied(&ctx.types[j], &ivs);
        let sort_e = self.mk_sort(elim);
        let body = self.mk_pi(major_ty, sort_e);
        let r = self.bind(&ivs, body, true);
        self.close(ivs.len() as u32);
        Ok(r)
    }

    fn build_minor_ty(&mut self, ctx: &mut IndCtx, mvars: &[ExprId], j: usize, ci: usize) -> R<ExprId> {
        let cd = ctx.types[j].ctors[ci].clone();
        let mut ih_tys: Vec<ExprId> = Vec::new();
        for f in &cd.fields {
            if let Some(rf) = &f.rec {
                let motive = mvars[rf.target];
                let field_app = self.mk_apps(f.var, &rf.arg_vars);
                let mut body = self.mk_apps(motive, &rf.indices);
                body = self.mk_app(body, field_app);
                let ih_ty = self.bind(&rf.arg_vars, body, true);
                ih_tys.push(ih_ty);
            }
        }
        let mut ihvars = Vec::with_capacity(ih_tys.len());
        for &ty in &ih_tys {
            let v = self.open(ty);
            ihvars.push(v);
        }
        let ctor_const = self.mk_const(cd.name, cd.ctor_levels);
        let mut args = cd.prefix_args.clone();
        for f in &cd.fields {
            args.push(f.var);
        }
        let ctor_term = self.mk_apps(ctor_const, &args);
        let mut res = self.mk_apps(mvars[j], &cd.result_indices);
        res = self.mk_app(res, ctor_term);
        let mut r = self.bind(&ihvars, res, true);
        self.close(ihvars.len() as u32);
        let fvars: Vec<ExprId> = cd.fields.iter().map(|f| f.var).collect();
        r = self.bind(&fvars, r, true);
        Ok(r)
    }

    fn build_rec_ty(&mut self, ctx: &mut IndCtx, mvars: &[ExprId], minvars: &[ExprId], j: usize) -> R<ExprId> {
        let mut cur = ctx.types[j].body_after_params;
        let num_indices = ctx.types[j].num_indices;
        let mut ivs = Vec::with_capacity(num_indices as usize);
        for _ in 0..num_indices {
            let (dom, body) = self.peel_pi_whnf(cur)?;
            let iv = self.open(dom);
            ivs.push(iv);
            cur = self.instantiate(body, iv);
        }
        let major_ty = self.type_applied(&ctx.types[j], &ivs);
        let major = self.open(major_ty);
        let mut res = self.mk_apps(mvars[j], &ivs);
        res = self.mk_app(res, major);
        let mut all: Vec<ExprId> = Vec::new();
        all.extend_from_slice(&ctx.pvars);
        all.extend_from_slice(mvars);
        all.extend_from_slice(minvars);
        all.extend_from_slice(&ivs);
        all.push(major);
        let r = self.bind(&all, res, true);
        self.close((ivs.len() + 1) as u32);
        Ok(r)
    }

    fn build_rule_rhs(
        &mut self,
        ctx: &mut IndCtx,
        mvars: &[ExprId],
        minvars: &[ExprId],
        rec_names: &[NameId],
        rec_levels: &[LevelsId],
        minor_offsets: &[usize],
        j: usize,
        ci: usize,
    ) -> R<ExprId> {
        let cd = ctx.types[j].ctors[ci].clone();
        let mut ih_terms: Vec<ExprId> = Vec::new();
        for f in &cd.fields {
            if let Some(rf) = &f.rec {
                let rec_const = self.mk_const(rec_names[rf.target], rec_levels[rf.target]);
                let field_app = self.mk_apps(f.var, &rf.arg_vars);
                let mut body = self.mk_apps(rec_const, &ctx.pvars);
                body = self.mk_apps(body, mvars);
                body = self.mk_apps(body, minvars);
                body = self.mk_apps(body, &rf.indices);
                body = self.mk_app(body, field_app);
                let term = if rf.arg_vars.is_empty() { body } else { self.bind(&rf.arg_vars, body, false) };
                ih_terms.push(term);
            }
        }
        let minor_var = minvars[minor_offsets[j] + ci];
        let mut body = self.mk_apps(minor_var, &cd.fields.iter().map(|f| f.var).collect::<Vec<_>>());
        body = self.mk_apps(body, &ih_terms);
        let mut all: Vec<ExprId> = Vec::new();
        all.extend_from_slice(&ctx.pvars);
        all.extend_from_slice(mvars);
        all.extend_from_slice(minvars);
        for f in &cd.fields {
            all.push(f.var);
        }
        Ok(self.bind(&all, body, false))
    }

    fn analyze_field(&mut self, ctx: &mut IndCtx, field: &mut FieldDesc) -> R<()> {
        let fty = self.whnf(field.ty)?;
        if !self.mentions_block(fty, &ctx.block_set) {
            field.rec = None;
            return Ok(());
        }
        let mut cur = fty;
        let mut arg_vars: Vec<ExprId> = Vec::new();
        loop {
            match self.node(cur) {
                Node::Pi(dom, body) => {
                    // the domain as it stands: reduction could forget the occurrence
                    if self.mentions_block(dom, &ctx.block_set) {
                        return reject("a recursive occurrence is not strictly positive");
                    }
                    let dom = self.whnf(dom)?;
                    let v = self.open(dom);
                    arg_vars.push(v);
                    cur = self.instantiate(body, v);
                    cur = self.whnf(cur)?;
                    // `Nat -> K Nat S`: nothing of the block is left, so the field is not recursive
                    if !self.mentions_block(cur, &ctx.block_set) {
                        self.close(arg_vars.len() as u32);
                        field.rec = None;
                        return Ok(());
                    }
                }
                _ => break,
            }
        }
        let (h, args) = self.spine(cur);
        let mut matched: Option<(usize, Vec<ExprId>)> = None;
        for j in 0..ctx.types.len() {
            let td = &ctx.types[j];
            if !td.is_aux {
                if self.same_term(h, td.head) && args.len() == ctx.num_params as usize + td.num_indices as usize {
                    if self.same_terms(&args[..ctx.num_params as usize], &ctx.pvars) {
                        matched = Some((j, args[ctx.num_params as usize..].to_vec()));
                        break;
                    }
                }
            } else {
                let (eh, eargs) = self.spine(td.head);
                if args.len() == eargs.len() + td.num_indices as usize
                    && self.same_term(h, eh)
                    && self.same_terms(&args[..eargs.len()], &eargs)
                {
                    matched = Some((j, args[eargs.len()..].to_vec()));
                    break;
                }
            }
        }
        let Some((j, indices)) = matched else {
            return reject("a field mentions the block but is not a positive recursive occurrence");
        };
        for &ix in &indices {
            if self.mentions_block(ix, &ctx.block_set) {
                return reject("a type of the block occurs inside the indices of a recursive field");
            }
        }
        field.rec = Some(RecField { target: j, arg_vars, indices });
        Ok(())
    }

    fn add_main_types(&mut self, ctx: &IndCtx, num_nested: u32) -> R<()> {
        for i in 0..ctx.block_names.len() {
            let td = &ctx.types[i];
            let ind = Induct {
                flags: td.flags,
                num_params: ctx.num_params,
                num_indices: td.num_indices,
                ctors: td.ctors.iter().map(|c| c.name).collect(),
                all: ctx.block_names.clone(),
                num_nested,
                level: td.level,
            };
            self.add_decl(Decl {
                name: td.name,
                uparams: ctx.uparams.clone(),
                ty: td.type_ty,
                kind: Kind::Induct(Box::new(ind)),
            })?;
        }
        Ok(())
    }

    fn add_main_ctors(&mut self, ctx: &IndCtx) -> R<()> {
        for c in &ctx.main_ctors_in {
            self.add_decl(Decl {
                name: c.name,
                uparams: ctx.uparams.clone(),
                ty: c.ty,
                kind: Kind::Ctor(Ctor {
                    induct: c.induct,
                    cidx: c.cidx,
                    num_params: c.num_params,
                    num_fields: c.num_fields,
                }),
            })?;
        }
        Ok(())
    }

    fn remove_main(&mut self, ctx: &IndCtx) {
        for &n in &ctx.block_names {
            self.env.remove(n);
        }
        for c in &ctx.main_ctors_in {
            if self.env.get(c.name).is_some() {
                self.env.remove(c.name)
            }
        }
    }

    /// Check the block, derive its recursors, compare them with the file's, add everything to the environment.
    pub fn add_inductive(&mut self, b: Block) -> R<()> {
        self.guard()?;
        if b.types.is_empty() {
            if b.ctors.is_empty() && b.recs.is_empty() {
                return Ok(());
            }
            return reject("inductive block has constructors or recursors but no types");
        }
        let uparams = b.types[0].uparams.clone();
        let num_params = b.types[0].num_params;
        self.check_uparams(&uparams)?;
        let block_names: Vec<NameId> = b.types.iter().map(|t| t.name).collect();
        let block_set: IdSet<NameId> = block_names.iter().copied().collect();
        let has_flags = b.types[0].flags.is_some();
        for t in &b.types {
            if t.flags.is_some() != has_flags {
                return reject("the types of a block disagree on having flags");
            }
        }
        // ---- step 1: names, uparams, params, all, ctors ----
        let mut all_names: IdSet<NameId> = IdSet::default();
        for t in &b.types {
            if self.env.get(t.name).is_some() {
                return reject("inductive type name is already declared");
            }
            if !all_names.insert(t.name) {
                return reject("duplicate name in the inductive block");
            }
            if t.uparams != uparams {
                return reject("inductive types disagree on universe parameters");
            }
            if t.num_params != num_params {
                return reject("inductive types disagree on the number of parameters");
            }
            if t.all != block_names {
                return reject("a type's all list is not the block's types in order");
            }
        }
        for t in &b.types {
            let cs: Vec<&CtorIn> = b.ctors.iter().filter(|c| c.induct == t.name).collect();
            if cs.len() != t.ctors.len() {
                return reject("a type's ctors list does not match the block's constructors");
            }
            for (i, c) in cs.iter().enumerate() {
                if c.name != t.ctors[i] {
                    return reject("a type's ctors list is not in the block's order");
                }
                if c.cidx != i as u32 {
                    return reject("a constructor's cidx is not its position");
                }
            }
        }
        for c in &b.ctors {
            if !block_set.contains(&c.induct) {
                return reject("a constructor belongs to a type outside the block");
            }
            if self.env.get(c.name).is_some() {
                return reject("constructor name is already declared");
            }
            if !all_names.insert(c.name) {
                return reject("duplicate name in the inductive block");
            }
            if c.uparams != uparams {
                return reject("a constructor's universe parameters disagree with the block");
            }
            if c.num_params != num_params {
                return reject("a constructor's number of parameters disagrees with the block");
            }
        }
        for r in &b.recs {
            if self.env.get(r.name).is_some() {
                return reject("recursor name is already declared");
            }
            if !all_names.insert(r.name) {
                return reject("duplicate name in the inductive block");
            }
            if r.all != block_names {
                return reject("a recursor's all list is not the block's types in order");
            }
        }
        let block_levels = {
            let ls: Vec<LevelId> = uparams.iter().map(|&u| self.lv.mk(LNode::Param(u))).collect();
            self.lv.mk_list(&ls)
        };

        // ---- step 2: the types' types, in the environment without the block ----
        let mut pvars: Vec<ExprId> = Vec::with_capacity(num_params as usize);
        let mut ptypes: Vec<ExprId> = Vec::with_capacity(num_params as usize);
        let mut bodies: Vec<ExprId> = Vec::with_capacity(b.types.len());
        let mut levels: Vec<LevelId> = Vec::with_capacity(b.types.len());
        for (k, t) in b.types.iter().enumerate() {
            self.check_closed_and_known(t.ty, &uparams)?;
            let tt = self.infer(t.ty, true)?;
            self.ensure_sort(tt)?;
            let mut cur = t.ty;
            if k == 0 {
                for _ in 0..num_params {
                    let (dom, body) = self.peel_pi_param(cur)?;
                    let dom = self.reduce_domain(dom, false)?;
                    let v = self.open(dom);
                    pvars.push(v);
                    ptypes.push(dom);
                    cur = self.instantiate(body, v);
                }
            } else {
                for i in 0..num_params as usize {
                    let (dom, body) = self.peel_pi_param(cur)?;
                    if !self.def_eq(dom, ptypes[i])? {
                        return reject("inductive types disagree on their parameter types");
                    }
                    cur = self.instantiate(body, pvars[i]);
                }
            }
            bodies.push(cur);
            let mut ivs = Vec::new();
            for _ in 0..t.num_indices {
                let (dom, body) = self.peel_pi_whnf(cur)?;
                let iv = self.open(dom);
                ivs.push(iv);
                cur = self.instantiate(body, iv);
            }
            let l = self.ensure_sort(cur)?;
            if k > 0 && !self.lv.eq(l, levels[0]) {
                return reject("inductive types live in different universes");
            }
            levels.push(l);
            self.close(ivs.len() as u32);
        }

        let mut ctx = IndCtx {
            uparams: uparams.clone(),
            num_params,
            pvars,
            ptypes,
            block_names: block_names.clone(),
            block_set: block_set.clone(),
            block_levels,
            types: Vec::new(),
            aux_keys: IdMap::default(),
            aux_queue: Vec::new(),
            scanned: IdSet::default(),
            has_flags,
            main_ctors_in: b.ctors.clone(),
        };
        for (k, t) in b.types.iter().enumerate() {
            let head = self.mk_const(t.name, block_levels);
            let pv = ctx.pvars.clone();
            ctx.types.push(TypeDesc {
                name: t.name,
                is_aux: false,
                head,
                app_prefix: pv,
                num_indices: t.num_indices,
                level: levels[k],
                body_after_params: bodies[k],
                ctors: Vec::new(),
                major: t.name,
                flags: t.flags.unwrap_or_default(),
                main_idx: Some(k),
                type_ty: t.ty,
            });
        }
        // set the flags we know now, add the main types and constructors to the environment
        if has_flags {
            for (i, t) in b.types.iter().enumerate() {
                ctx.types[i].flags = t.flags.unwrap();
            }
        } else {
            for i in 0..b.types.len() {
                let td = &ctx.types[i];
                ctx.types[i].flags = Flags {
                    is_rec: false,
                    is_impredicative: false,
                    is_k: false,
                    has_projections: td.ctors.len() == 1 && td.num_indices == 0,
                    has_eta: false,
                    has_large_elim: false,
                };
            }
        }
        self.add_main_types(&ctx, 0)?;
        // parse the main constructors (opening their field variables, kept open)
        for c in &b.ctors {
            let k = match b.types.iter().position(|t| t.name == c.induct) {
                Some(k) => k,
                None => return reject("constructor belongs to no type of the block"),
            };
            let head = ctx.types[k].head;
            let pv = ctx.pvars.clone();
            let ni = ctx.types[k].num_indices;
            let expected = self.mk_apps(head, &pv);
            let cd = self.parse_ctor(&mut ctx, c.ty, c.name, block_levels, &pv, expected, ni, c.num_fields)?;
            ctx.types[k].ctors.push(cd);
        }
        // nested occurrences (breadth-first: main fields first, then the auxiliary types in order)
        for k in 0..b.types.len() {
            for ci in 0..ctx.types[k].ctors.len() {
                let flds: Vec<ExprId> = ctx.types[k].ctors[ci].fields.iter().map(|f| f.raw).collect();
                for fty in flds {
                    self.scan_nested_expr(&mut ctx, fty)?;
                }
            }
        }
        self.process_aux_queue(&mut ctx)?;
        let num_main = b.types.len();
        let num_aux = ctx.types.len() - num_main;
        let num_ext = ctx.types.len();

        // is_rec is a property of the block and of its constructors' types as they are written: a field counts when its
        // domain names a type of the block, also where reduction would forget the name. (A nested type comes from such
        // a field, so its constructors add nothing.) When the domain of a parameter names it: no answer.
        let mut block_is_rec = false;
        for c in &b.ctors {
            let (mut t, mut i) = (c.ty, 0);
            while let Node::Pi(d, rest) = self.node(t) {
                let param = i < ctx.num_params;
                if (param || !block_is_rec) && self.mentions_block(d, &ctx.block_set) {
                    if param {
                        return decline("the type of a constructor's parameter names a type of the block");
                    }
                    block_is_rec = true;
                }
                (t, i) = (rest, i + 1);
            }
        }

        // field sorts
        for k in 0..num_ext {
            for ci in 0..ctx.types[k].ctors.len() {
                for fi in 0..ctx.types[k].ctors[ci].fields.len() {
                    let fty = ctx.types[k].ctors[ci].fields[fi].ty;
                    let tt = self.infer(fty, true)?;
                    let s = self.ensure_sort(tt)?;
                    ctx.types[k].ctors[ci].fields[fi].sort = Some(s);
                }
            }
        }

        // ---- flags ----
        if has_flags {
            let mut impred: Option<bool> = None;
            let mut large: Option<bool> = None;
            for (i, t) in b.types.iter().enumerate() {
                let f = t.flags.unwrap();
                let td = &ctx.types[i];
                if t.is_rec != block_is_rec || f.is_rec != block_is_rec {
                    return reject("isRec is not the exact syntactic property");
                }
                if t.num_nested as usize != num_aux {
                    return reject("numNested does not match the nested occurrences");
                }
                if f.is_impredicative && !self.lv.is_zero(td.level) {
                    return reject("an impredicative type is not in Prop");
                }
                match impred {
                    None => impred = Some(f.is_impredicative),
                    Some(x) if x != f.is_impredicative => return reject("types disagree on isImpredicative"),
                    _ => {}
                }
                if f.has_projections && (td.ctors.len() != 1 || td.num_indices != 0 || f.is_impredicative) {
                    return reject("hasProjections is not allowed for this type");
                }
                if f.has_eta && (!f.has_projections || f.is_rec) {
                    return reject("hasEta is not allowed for this type");
                }
                if f.is_k {
                    let ok = self.lv.is_zero(td.level)
                        && num_main == 1
                        && num_aux == 0
                        && td.ctors.len() == 1
                        && td.ctors[0].num_fields == 0;
                    if !ok {
                        return reject("isK is not allowed for this type");
                    }
                }
                if f.has_large_elim {
                    let ok = self.lv.is_never_zero(td.level)
                        || (num_main == 1
                            && num_aux == 0
                            && !f.is_impredicative
                            && (td.ctors.is_empty() || f.has_eta || f.is_k));
                    if !ok {
                        return reject("hasLargeElim is not allowed for this type");
                    }
                }
                match large {
                    None => large = Some(f.has_large_elim),
                    Some(x) if x != f.has_large_elim => return reject("types disagree on hasLargeElim"),
                    _ => {}
                }
            }
            let imp = impred.unwrap_or(false);
            let lg = large.unwrap_or(false);
            for t in &b.types {
                self.env.remove(t.name);
            }
            self.add_main_types(&ctx, num_aux as u32)?;
            for j in num_main..num_ext {
                ctx.types[j].flags = Flags {
                    is_rec: false,
                    is_impredicative: imp,
                    is_k: false,
                    has_projections: false,
                    has_eta: false,
                    has_large_elim: lg,
                };
            }
        } else {
            // format 3.1.0: derive the flags the old kernel used
            let derive = |k: usize, td: &TypeDesc, types: &[TypeDesc], lv: &mut crate::level::Levels| -> Flags {
                let zero = lv.is_zero(td.level);
                let mut has_nonproof = false;
                for cd in &td.ctors {
                    for f in &cd.fields {
                        if !lv.leq(sort_of(f), 0) {
                            has_nonproof = true;
                        }
                    }
                }
                let imp = zero && has_nonproof;
                let mut f = Flags::default();
                f.is_rec = block_is_rec;
                f.is_impredicative = imp;
                f.has_projections = td.ctors.len() == 1 && td.num_indices == 0 && !imp;
                f.has_eta = f.has_projections && !block_is_rec;
                f.is_k = zero && !imp && num_ext == 1 && td.ctors.len() == 1 && td.ctors[0].num_fields == 0;
                f.has_large_elim = if !zero {
                    true
                } else if num_ext != 1 {
                    false
                } else if td.ctors.is_empty() {
                    true
                } else if td.ctors.len() == 1 {
                    let cd = &td.ctors[0];
                    let mut ok = true;
                    for fld in &cd.fields {
                        let s = sort_of(fld);
                        let is_proof = lv.leq(s, 0);
                        let direct = cd.prefix_args.contains(&fld.var) || cd.result_indices.contains(&fld.var);
                        if !is_proof && !direct {
                            ok = false;
                            break;
                        }
                    }
                    ok
                } else {
                    false
                };
                let _ = k;
                let _ = types;
                f
            };
            for i in 0..num_ext {
                let td = ctx.types[i].clone();
                let f = derive(i, &td, &ctx.types, &mut self.lv);
                ctx.types[i].flags = f;
            }
            // re-add the main types with their final flags
            for t in &b.types {
                self.env.remove(t.name);
            }
            self.add_main_types(&ctx, num_aux as u32)?;
        }

        // ---- well-typedness of every constructor type ----
        for k in 0..num_ext {
            for ci in 0..ctx.types[k].ctors.len() {
                let cty = ctx.types[k].ctors[ci].closed_ty;
                self.check_closed_and_known(cty, &uparams)?;
                let tt = self.infer(cty, true)?;
                self.ensure_sort(tt)?;
            }
        }
        // Only now: the types of the constructors were judged with nothing but the block's types declared. A
        // constructor's type that names a constructor of its own block, or projects from a field whose type is in the
        // block, is refused.
        self.add_main_ctors(&ctx)?;

        // ---- universe check ----
        for k in 0..num_ext {
            if ctx.types[k].flags.is_impredicative {
                continue;
            }
            let level = ctx.types[k].level;
            for cd in &ctx.types[k].ctors {
                for f in &cd.fields {
                    let s = sort_of(f);
                    if !self.lv.leq(s, level) {
                        return reject("a constructor field lives in a universe larger than the type's");
                    }
                }
            }
        }

        // ---- positivity ----
        for k in 0..num_ext {
            for ci in 0..ctx.types[k].ctors.len() {
                let n = ctx.types[k].ctors[ci].fields.len();
                for fi in 0..n {
                    let mut f = ctx.types[k].ctors[ci].fields[fi].clone();
                    self.analyze_field(&mut ctx, &mut f)?;
                    ctx.types[k].ctors[ci].fields[fi] = f;
                }
            }
        }

        // ---- recursors ----
        let mut minor_offsets = vec![0usize; num_ext];
        let mut num_minors = 0usize;
        for j in 0..num_ext {
            minor_offsets[j] = num_minors;
            num_minors += ctx.types[j].ctors.len();
        }
        let t0 = b.types[0].name;
        let mut rec_names: Vec<NameId> = Vec::with_capacity(num_ext);
        let mut rec_uparams: Vec<Vec<NameId>> = Vec::with_capacity(num_ext);
        let mut rec_levels: Vec<LevelsId> = Vec::with_capacity(num_ext);
        let mut elim_levels: Vec<LevelId> = Vec::with_capacity(num_ext);
        let mut aux_counter = 0usize;
        for j in 0..num_ext {
            let td = &ctx.types[j];
            let name = if !td.is_aux {
                self.nm.str(td.name, "rec")
            } else {
                aux_counter += 1;
                self.nm.str(t0, &format!("rec_{}", aux_counter))
            };
            rec_names.push(name);
            let ups = if td.flags.has_large_elim {
                let mut nu = self.nm.str(0, "u");
                let mut k = 1usize;
                while ctx.uparams.contains(&nu) {
                    nu = self.nm.str(0, &format!("u_{}", k));
                    k += 1;
                }
                let mut v = vec![nu];
                v.extend_from_slice(&ctx.uparams);
                v
            } else {
                ctx.uparams.clone()
            };
            let ls: Vec<LevelId> = ups.iter().map(|&u| self.lv.mk(LNode::Param(u))).collect();
            let ls = self.lv.mk_list(&ls);
            let elim = if td.flags.has_large_elim { self.lv.mk(LNode::Param(ups[0])) } else { 0 };
            rec_uparams.push(ups);
            rec_levels.push(ls);
            elim_levels.push(elim);
        }
        let mut motive_tys = Vec::with_capacity(num_ext);
        for j in 0..num_ext {
            let mt = self.build_motive_ty(&mut ctx, j, elim_levels[j])?;
            motive_tys.push(mt);
        }
        let mut mvars = Vec::with_capacity(num_ext);
        for j in 0..num_ext {
            let v = self.open(motive_tys[j]);
            mvars.push(v);
        }
        let mut minor_tys = Vec::with_capacity(num_minors);
        for j in 0..num_ext {
            for ci in 0..ctx.types[j].ctors.len() {
                let mt = self.build_minor_ty(&mut ctx, &mvars, j, ci)?;
                minor_tys.push(mt);
            }
        }
        let mut minvars = Vec::with_capacity(num_minors);
        for i in 0..num_minors {
            let v = self.open(minor_tys[i]);
            minvars.push(v);
        }
        let mut rec_tys = Vec::with_capacity(num_ext);
        for j in 0..num_ext {
            let rt = self.build_rec_ty(&mut ctx, &mvars, &minvars, j)?;
            rec_tys.push(rt);
        }
        let mut rec_rules: Vec<Vec<Rule>> = Vec::with_capacity(num_ext);
        for j in 0..num_ext {
            let mut rules = Vec::new();
            let want = if has_flags { ctx.types[j].flags.has_large_elim } else { true };
            if want {
                for ci in 0..ctx.types[j].ctors.len() {
                    let rhs = self.build_rule_rhs(
                        &mut ctx,
                        &mvars,
                        &minvars,
                        &rec_names,
                        &rec_levels,
                        &minor_offsets,
                        j,
                        ci,
                    )?;
                    let cd = &ctx.types[j].ctors[ci];
                    rules.push(Rule { ctor: cd.name, num_fields: cd.num_fields, rhs });
                }
            }
            rec_rules.push(rules);
        }

        // Add the derived recursors temporarily: the file's recursor types and rules are compared with
        // them, and the rules mention the recursors themselves.
        for j in 0..num_ext {
            let td = &ctx.types[j];
            let rec = Rec {
                num_params: ctx.num_params,
                num_indices: td.num_indices,
                num_motives: num_ext as u32,
                num_minors: num_minors as u32,
                k: td.flags.is_k,
                rules: rec_rules[j].clone(),
                major: td.major,
            };
            self.add_decl(Decl {
                name: rec_names[j],
                uparams: rec_uparams[j].clone(),
                ty: rec_tys[j],
                kind: Kind::Rec(Box::new(rec)),
            })?;
        }

        // ---- compare with the file's recursors ----
        let mut matched: IdSet<NameId> = IdSet::default();
        for r in &b.recs {
            let j = match rec_names.iter().position(|&n| n == r.name) {
                Some(j) => j,
                None => return reject("a recursor is not one of the derived recursors"),
            };
            if !matched.insert(r.name) {
                return reject("duplicate recursor");
            }
            let td = &ctx.types[j];
            if r.uparams != rec_uparams[j] {
                return reject("recursor universe parameters do not match");
            }
            if r.num_params != ctx.num_params {
                return reject("recursor numParams does not match");
            }
            if r.num_indices != td.num_indices {
                return reject("recursor numIndices does not match");
            }
            if r.num_motives as usize != num_ext {
                return reject("recursor numMotives does not match");
            }
            if r.num_minors as usize != num_minors {
                return reject("recursor numMinors does not match");
            }
            if r.k != td.flags.is_k {
                return reject("recursor k does not match isK");
            }
            if r.ty != rec_tys[j] {
                let ok = self.pi_count(r.ty) == self.pi_count(rec_tys[j]) && {
                    // `infer` does not ask whether a level parameter is declared
                    self.check_closed_and_known(r.ty, &rec_uparams[j])?;
                    let t = self.infer(r.ty, true)?;
                    self.ensure_sort(t)?;
                    self.def_eq(r.ty, rec_tys[j])?
                };
                if !ok {
                    if crate::read::SWITCHES && std::env::var_os("LKE_DEBUG_IND").is_some() {
                        let a = self.dump_expr(r.ty, 0);
                        let b = self.dump_expr(rec_tys[j], 0);
                        eprintln!("FILE: {}\nOURS: {}", a, b);
                    }
                    return reject("recursor type does not match the derived type");
                }
            }
            let dr = &rec_rules[j];
            if r.rules.len() != dr.len() {
                return reject("recursor has the wrong number of rules");
            }
            for (d, fr) in dr.iter().zip(&r.rules) {
                if fr.ctor != d.ctor {
                    return reject("a recursor's rules are not one for each constructor in their order");
                }
                if fr.num_fields != d.num_fields {
                    return reject("a recursor rule's numFields does not match");
                }
                if fr.rhs != d.rhs {
                    let ok = self.lam_count(fr.rhs) == self.lam_count(d.rhs) && {
                        self.check_closed_and_known(fr.rhs, &rec_uparams[j])?;
                        let _ = self.infer(fr.rhs, true)?;
                        self.def_eq(fr.rhs, d.rhs)?
                    };
                    if !ok {
                        return reject("a recursor rule's right side does not match");
                    }
                }
            }
        }
        if matched.len() != num_ext {
            return reject("a derived recursor is missing from the file");
        }

        // Put the file's own spelling of the recursor types and rules into the environment (they are
        // def-eq to ours and their expressions survive the reset after this declaration).
        for j in 0..num_ext {
            self.env.remove(rec_names[j]);
            let td = &ctx.types[j];
            let r = b.recs.iter().find(|x| x.name == rec_names[j]).unwrap();
            let rec = Rec {
                num_params: ctx.num_params,
                num_indices: td.num_indices,
                num_motives: num_ext as u32,
                num_minors: num_minors as u32,
                k: td.flags.is_k,
                rules: r.rules.clone(),
                major: td.major,
            };
            self.add_decl(Decl {
                name: rec_names[j],
                uparams: rec_uparams[j].clone(),
                ty: r.ty,
                kind: Kind::Rec(Box::new(rec)),
            })?;
        }
        self.close(ctx.num_params);
        Ok(())
    }

    fn pi_count(&self, mut e: ExprId) -> usize {
        let mut n = 0;
        while let Node::Pi(_, b) = self.node(e) {
            n += 1;
            e = b;
        }
        n
    }

    fn lam_count(&self, mut e: ExprId) -> usize {
        let mut n = 0;
        while let Node::Lam(_, b) = self.node(e) {
            n += 1;
            e = b;
        }
        n
    }
}
