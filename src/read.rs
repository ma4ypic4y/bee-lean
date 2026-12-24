//! From the lines of an export to calls of the kernel.
use crate::env::*;
use crate::inductive::*;
use crate::json::{self, Json};
use crate::kernel::*;
use crate::level::LNode;
use crate::name::FileNames;
use crate::nat::Nat;
use crate::read_window::*;
use std::io::Write;

/// The tables of the file: file index -> interned id. Index 0 is the anonymous name / the level zero.
pub struct Tables {
    /// format 3.2.0: inductive types carry the five flags and `byteArrayVal` exists
    pub has_flags: bool,
    pub names: FileNames,
    pub levels: Vec<LevelId>,
    /// None: expression i is node i + 1. A file that repeats an expression, or has `mdata`, gets a map from that block
    /// on
    map: Option<Vec<ExprId>>,
    /// a line of the file is `mdata`: no node keeps it, and Lean compares the types of a block and its recursors, and the
    /// quotient constants, as they are written; what a recursor holds may come out of a definition as well
    mdata: bool,
    /// where the lines after the last declaration begin: place in the file, number of names and levels
    block: (u64, usize, usize),
    /// read that block again, with a map
    again: bool,
    /// an unsafe or partial declaration was seen (not added; the file answers Decline if nothing else is wrong)
    unsafe_seen: bool,
    pub first: bool,
    meta: bool,
    ndecl: usize,
    trace: bool,
    /// Test builds only (`SWITCHES`), `LKE_READ_ONLY=1`: nothing is checked, every constant is taken as declared, the
    /// answer is Decline. What was read is written to the standard output if `LKE_DUMP=1`, so that two readers can be
    /// compared byte for byte.
    pub read_only: bool,
    /// Debugging, with `read_only`: the number of the file's first expression (`LKE_FIRST=n`), so that a small file can
    /// have numbers of nine digits. Else 0.
    from: u32,
    log: Option<Box<std::io::BufWriter<std::io::Stdout>>>,
    /// Test builds only, `LKE_PLAIN=1`: only the plain JSON parser reads.
    pub plain: bool,
    pub fast: crate::read_fast::Fast,
}
impl Tables {
    /// Number of expressions read.
    fn exprs(&self, k: &Kernel) -> usize {
        match &self.map {
            Some(m) => m.len(),
            None => k.ex.filed() - 1,
        }
    }
    /// The number of the line being read, from 1: each line before it is one entry of a table, or `meta`.
    fn line(&self, k: &Kernel) -> usize {
        self.names.len() - 1 + self.levels.len() - 1 + self.exprs(k) + self.ndecl + self.meta as usize + 1
    }
    fn say(&mut self, f: impl FnOnce() -> String) {
        if let Some(l) = &mut self.log {
            let _ = writeln!(l, "{}", f());
        }
    }
}

fn as_obj<'a>(j: &'a Json, what: &str) -> R<&'a [(String, Json)]> {
    match j {
        Json::Obj(o) => Ok(o),
        _ => reject(format!("{what}: expected an object")),
    }
}
fn as_arr<'a>(j: &'a Json, what: &str) -> R<&'a [Json]> {
    match j {
        Json::Arr(a) => Ok(a),
        _ => reject(format!("{what}: expected an array")),
    }
}
fn as_str<'a>(j: &'a Json, what: &str) -> R<&'a str> {
    match j {
        Json::Str(s) => Ok(s),
        _ => reject(format!("{what}: expected a string")),
    }
}
fn as_bool(j: &Json, what: &str) -> R<bool> {
    match j {
        Json::Bool(b) => Ok(*b),
        _ => reject(format!("{what}: expected a boolean")),
    }
}
/// A natural number: digits only, no sign, fraction, exponent or leading zero.
fn as_nat<'a>(j: &'a Json, what: &str) -> R<&'a str> {
    match j {
        Json::Num(s) => {
            let b = s.as_bytes();
            if b == b"-0" {
                // Lean's reader takes it for 0, and no exporter writes it: a limit of ours, not a fault of the file
                return decline(format!("{what}: a zero with a sign"));
            }
            if b.is_empty() || !b.iter().all(|c| c.is_ascii_digit()) {
                return reject(format!("{what}: not a natural: {s}"));
            }
            if b.len() > 1 && b[0] == b'0' {
                return reject(format!("{what}: leading zero: {s}"));
            }
            Ok(s)
        }
        _ => reject(format!("{what}: expected a natural")),
    }
}
/// The test builds listen to the environment (`LKE_READ_ONLY`, `LKE_DUMP`, `LKE_TRACE`, `LKE_PLAIN`); the program
/// itself reads nothing but its file.
pub const SWITCHES: bool = cfg!(any(switches, audit, tiny, narrow, twins, engine_all));
fn as_u32(j: &Json, what: &str) -> R<u32> {
    let s = as_nat(j, what)?;
    let mut v: u32 = 0;
    for c in s.bytes() {
        v = v
            .checked_mul(10)
            .and_then(|x| x.checked_add((c - b'0') as u32))
            .ok_or_else(|| Stop::Reject(format!("{what}: too large: {s}")))?;
    }
    Ok(v)
}
/// A number that may be larger than ours without a fault of the file, and then means what the largest means: the height
/// in a definition's hint (it only orders the unfolding) and the field of a projection (no structure has so many; one
/// that is used is refused as a field that is not there).
fn as_u32_or_most(j: &Json, what: &str) -> R<u32> {
    Ok(as_nat(j, what)?.parse().unwrap_or(u32::MAX))
}

fn has(o: &[(String, Json)], k: &str) -> bool {
    o.iter().any(|(x, _)| x == k)
}
/// Exactly the keys `keys`, each once (the JSON parser already refused duplicates).
fn check_keys(o: &[(String, Json)], keys: &[&str], what: &str) -> R<()> {
    for (k, _) in o {
        if !keys.iter().any(|x| *x == k) {
            return reject(format!("{what}: unknown key {k}"));
        }
    }
    if o.len() != keys.len() {
        return reject(format!("{what}: missing key"));
    }
    Ok(())
}
/// The value of a key that `check_keys` accepted.
fn field<'a>(o: &'a [(String, Json)], k: &str) -> &'a Json {
    &o.iter().find(|(x, _)| x == k).unwrap().1
}

fn check_binder_info(s: &str) -> R<()> {
    match s {
        "default" | "implicit" | "strictImplicit" | "instImplicit" => Ok(()),
        _ => reject(format!("binderInfo: {s}")),
    }
}

fn hex_digit(c: u8) -> R<u8> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        _ => reject("byteArrayVal: not lowercase hexadecimal"),
    }
}
fn parse_hex(s: &str) -> R<Vec<u8>> {
    let b = s.as_bytes();
    if b.len() % 2 != 0 {
        return reject("byteArrayVal: odd number of hex digits");
    }
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i < b.len() {
        let hi = hex_digit(b[i])?;
        let lo = hex_digit(b[i + 1])?;
        out.push((hi << 4) | lo);
        i += 2;
    }
    Ok(out)
}

fn parse_hint(j: &Json) -> R<Hint> {
    match j {
        Json::Str(s) => match s.as_str() {
            "opaque" => Ok(Hint::Opaque),
            "abbrev" => Ok(Hint::Abbrev),
            _ => reject(format!("def.hints: {s}")),
        },
        Json::Obj(o) => {
            check_keys(o, &["regular"], "def.hints")?;
            Ok(Hint::Regular(as_u32_or_most(field(o, "regular"), "def.hints.regular")?))
        }
        _ => reject("def.hints: expected a string or an object"),
    }
}

impl Kernel {
    fn name_ref(&self, t: &Tables, j: &Json) -> R<NameId> {
        let i = as_u32(j, "name index")? as usize;
        t.names.get(i).copied().ok_or_else(|| Stop::Reject(format!("name index {i} is not defined")))
    }
    fn level_ref(&self, t: &Tables, j: &Json) -> R<LevelId> {
        let i = as_u32(j, "level index")? as usize;
        t.levels.get(i).copied().ok_or_else(|| Stop::Reject(format!("level index {i} is not defined")))
    }
    fn expr_ref(&self, t: &Tables, j: &Json) -> R<ExprId> {
        let i = as_u32(j, "expression index")?;
        let n = match &t.map {
            None => self.ex.of_file(i),
            Some(m) => m.get(i as usize).copied(),
        };
        n.ok_or_else(|| Stop::Reject(format!("expression index {i} is not defined")))
    }
    fn name_list(&self, t: &Tables, j: &Json, what: &str) -> R<Vec<NameId>> {
        let a = as_arr(j, what)?;
        let mut v = Vec::with_capacity(a.len());
        for x in a {
            v.push(self.name_ref(t, x)?);
        }
        Ok(v)
    }
    fn level_list(&mut self, t: &Tables, j: &Json, what: &str) -> R<LevelsId> {
        let a = as_arr(j, what)?;
        let mut ls = Vec::with_capacity(a.len());
        for x in a {
            ls.push(self.level_ref(t, x)?);
        }
        Ok(self.lv.mk_list(&ls))
    }

    fn read_meta(&mut self, t: &mut Tables, o: &[(String, Json)]) -> R<()> {
        check_keys(o, &["meta"], "meta")?;
        let m = as_obj(field(o, "meta"), "meta")?;
        // Lenient: only format.version matters; a meta that names no format is read as 3.2.0.
        let mut ver: Option<&str> = None;
        if let Some((_, f)) = m.iter().find(|(k, _)| k == "format") {
            if let Json::Obj(fo) = f {
                if let Some((_, v)) = fo.iter().find(|(k, _)| k == "version") {
                    if let Json::Str(s) = v {
                        ver = Some(s.as_str());
                    }
                }
            }
        }
        t.has_flags = match ver {
            None | Some("3.2.0") => true,
            Some("3.1.0") => false,
            Some(v) => return decline(format!("format version {v}")),
        };
        self.format_320 = t.has_flags;
        t.meta = true;
        Ok(())
    }

    fn read_name_line(&mut self, t: &mut Tables, o: &[(String, Json)]) -> R<()> {
        let has_str = has(o, "str");
        let has_num = has(o, "num");
        if has_str == has_num {
            return reject("name line: need exactly one of str and num");
        }
        let k = if has_str { "str" } else { "num" };
        check_keys(o, &["in", k], "name")?;
        let idx = as_u32(field(o, "in"), "in")?;
        if idx as usize != t.names.len() {
            return reject(format!("in: expected {}, got {idx}", t.names.len()));
        }
        let id = if has_str {
            let s = as_obj(field(o, "str"), "str")?;
            check_keys(s, &["pre", "str"], "str")?;
            let pre = self.name_ref(t, field(s, "pre"))?;
            let text = as_str(field(s, "str"), "str.str")?;
            self.nm.str(pre, text)
        } else {
            let n = as_obj(field(o, "num"), "num")?;
            check_keys(n, &["pre", "i"], "num")?;
            let pre = self.name_ref(t, field(n, "pre"))?;
            let text = as_nat(field(n, "i"), "num.i")?;
            self.nm.num(pre, text)
        };
        t.names.push(id);
        Ok(())
    }

    fn read_level_line(&mut self, t: &mut Tables, o: &[(String, Json)]) -> R<()> {
        let kinds = ["succ", "max", "imax", "param"];
        let mut k = None;
        for &x in &kinds {
            if has(o, x) {
                if k.is_some() {
                    return reject("level line: several kinds");
                }
                k = Some(x);
            }
        }
        let k = k.ok_or_else(|| Stop::Reject("level line: no kind".into()))?;
        check_keys(o, &["il", k], "level")?;
        let idx = as_u32(field(o, "il"), "il")?;
        if idx as usize != t.levels.len() {
            return reject(format!("il: expected {}, got {idx}", t.levels.len()));
        }
        let node = match k {
            "succ" => LNode::Succ(self.level_ref(t, field(o, "succ"))?),
            "max" | "imax" => {
                let a = as_arr(field(o, k), k)?;
                if a.len() != 2 {
                    return reject(format!("{k}: expected two levels"));
                }
                let x = self.level_ref(t, &a[0])?;
                let y = self.level_ref(t, &a[1])?;
                if k == "max" {
                    LNode::Max(x, y)
                } else {
                    LNode::IMax(x, y)
                }
            }
            "param" => LNode::Param(self.name_ref(t, field(o, "param"))?),
            _ => unreachable!(),
        };
        let id = self.lv.mk(node);
        self.lv.line(id);
        t.levels.push(id);
        Ok(())
    }

    fn read_expr_line(&mut self, t: &mut Tables, o: &[(String, Json)]) -> R<()> {
        let kinds = [
            "bvar",
            "sort",
            "const",
            "app",
            "lam",
            "forallE",
            "letE",
            "proj",
            "natVal",
            "strVal",
            "byteArrayVal",
            "mdata",
        ];
        let mut k = None;
        for &x in &kinds {
            if has(o, x) {
                if k.is_some() {
                    return reject("expression line: several kinds");
                }
                k = Some(x);
            }
        }
        let k = k.ok_or_else(|| Stop::Reject("expression line: no kind".into()))?;
        if k == "byteArrayVal" && !t.has_flags {
            return reject("byteArrayVal needs format 3.2.0");
        }
        check_keys(o, &["ie", k], "expression")?;
        let idx = as_u32(field(o, "ie"), "ie")?;
        if idx as usize != t.exprs(self) {
            return reject(format!("ie: expected {}, got {idx}", t.exprs(self)));
        }
        let next = self.ex.nfile;
        let id = match k {
            "bvar" => {
                let n = as_u32(field(o, "bvar"), "bvar")?;
                if n == u32::MAX {
                    return reject("bvar out of range");
                }
                self.mk_bvar(n)
            }
            "sort" => {
                let l = self.level_ref(t, field(o, "sort"))?;
                self.mk_sort(l)
            }
            "const" => {
                let c = as_obj(field(o, "const"), "const")?;
                check_keys(c, &["name", "us"], "const")?;
                let n = self.name_ref(t, field(c, "name"))?;
                let us = self.level_list(t, field(c, "us"), "const.us")?;
                self.mk_const(n, us)
            }
            "app" => {
                let a = as_obj(field(o, "app"), "app")?;
                check_keys(a, &["fn", "arg"], "app")?;
                let f = self.expr_ref(t, field(a, "fn"))?;
                let x = self.expr_ref(t, field(a, "arg"))?;
                self.mk_app(f, x)
            }
            "lam" | "forallE" => {
                let b = as_obj(field(o, k), k)?;
                check_keys(b, &["name", "type", "body", "binderInfo"], k)?;
                let _ = self.name_ref(t, field(b, "name"))?;
                let ty = self.expr_ref(t, field(b, "type"))?;
                let body = self.expr_ref(t, field(b, "body"))?;
                check_binder_info(as_str(field(b, "binderInfo"), "binderInfo")?)?;
                if k == "lam" {
                    self.mk_lam(ty, body)
                } else {
                    self.mk_pi(ty, body)
                }
            }
            "letE" => {
                let b = as_obj(field(o, "letE"), "letE")?;
                check_keys(b, &["name", "type", "value", "body", "nondep"], "letE")?;
                let _ = self.name_ref(t, field(b, "name"))?;
                let ty = self.expr_ref(t, field(b, "type"))?;
                let val = self.expr_ref(t, field(b, "value"))?;
                let body = self.expr_ref(t, field(b, "body"))?;
                let nondep = as_bool(field(b, "nondep"), "letE.nondep")?;
                let e = self.mk_let(ty, val, body);
                if e == next && nondep {
                    crate::heap::set_nondep(e)
                } else if (crate::heap::nd(e).flags & crate::heap::F_NONDEP != 0) != nondep {
                    self.text.two_lets.insert(e);
                }
                e
            }
            "proj" => {
                let p = as_obj(field(o, "proj"), "proj")?;
                check_keys(p, &["typeName", "idx", "struct"], "proj")?;
                let s = self.name_ref(t, field(p, "typeName"))?;
                let i = as_u32_or_most(field(p, "idx"), "proj.idx")?;
                let x = self.expr_ref(t, field(p, "struct"))?;
                self.mk_proj(s, i, x)
            }
            "natVal" => {
                let s = as_str(field(o, "natVal"), "natVal")?;
                let n = match Nat::from_decimal(s) {
                    Some(n) => n,
                    // as with `-0`: Lean's reader takes it
                    None if s.starts_with('0') && s.bytes().all(|c| c.is_ascii_digit()) => {
                        return decline("natVal: a zero in front")
                    }
                    None => return reject(format!("natVal: bad natural {s:?}")),
                };
                self.mk_nat(n)
            }
            "strVal" => {
                let s = as_str(field(o, "strVal"), "strVal")?;
                self.mk_str(s)
            }
            "byteArrayVal" => {
                let s = as_str(field(o, "byteArrayVal"), "byteArrayVal")?;
                let bytes = parse_hex(s)?;
                self.mk_bytes(&bytes)
            }
            "mdata" => {
                let m = as_obj(field(o, "mdata"), "mdata")?;
                check_keys(m, &["expr", "data"], "mdata")?;
                let e = self.expr_ref(t, field(m, "expr"))?;
                let _ = as_obj(field(m, "data"), "mdata.data")?;
                t.mdata = true;
                if cfg!(twins) {
                    let r = *crate::heap::nd(e);
                    let id =
                        self.ex.put_file(r.tag, r.a, r.b, crate::heap::key_c(&r), r.flags & crate::heap::F_LP != 0);
                    self.ex.enter(id);
                    id
                } else {
                    e
                }
            }
            _ => unreachable!(),
        };
        if self.ex.nfile > next {
            self.node_facts(next)
        }
        match &mut t.map {
            Some(m) => {
                self.ex.merged |= id < next;
                m.push(id);
            }
            None => t.again = id != next, // `mdata`: this line has no node of its own
        }
        Ok(())
    }

    fn read_axiom(&mut self, t: &mut Tables, o: &[(String, Json)]) -> R<()> {
        check_keys(o, &["name", "levelParams", "type", "isUnsafe"], "axiom")?;
        let name = self.name_ref(t, field(o, "name"))?;
        let uparams = self.name_list(t, field(o, "levelParams"), "axiom.levelParams")?;
        let ty = self.expr_ref(t, field(o, "type"))?;
        let unsafe_ = as_bool(field(o, "isUnsafe"), "axiom.isUnsafe")?;
        self.take_axiom(t, name, uparams, ty, unsafe_)
    }

    fn read_def(&mut self, t: &mut Tables, o: &[(String, Json)]) -> R<()> {
        check_keys(o, &["name", "levelParams", "type", "value", "hints", "safety", "all"], "def")?;
        let name = self.name_ref(t, field(o, "name"))?;
        let uparams = self.name_list(t, field(o, "levelParams"), "def.levelParams")?;
        let ty = self.expr_ref(t, field(o, "type"))?;
        let value = self.expr_ref(t, field(o, "value"))?;
        let hint = parse_hint(field(o, "hints"))?;
        let safety = as_str(field(o, "safety"), "def.safety")?;
        let unsafe_ = match safety {
            "safe" => false,
            "unsafe" | "partial" => true,
            _ => return reject(format!("def.safety: {safety}")),
        };
        let _ = self.name_list(t, field(o, "all"), "def.all")?;
        self.take_def(t, name, uparams, ty, value, hint, unsafe_)
    }

    fn read_thm(&mut self, t: &mut Tables, o: &[(String, Json)]) -> R<()> {
        check_keys(o, &["name", "levelParams", "type", "value", "all"], "thm")?;
        let name = self.name_ref(t, field(o, "name"))?;
        let uparams = self.name_list(t, field(o, "levelParams"), "thm.levelParams")?;
        let ty = self.expr_ref(t, field(o, "type"))?;
        let value = self.expr_ref(t, field(o, "value"))?;
        let _ = self.name_list(t, field(o, "all"), "thm.all")?;
        self.take_thm(t, name, uparams, ty, value)
    }

    fn read_opaque(&mut self, t: &mut Tables, o: &[(String, Json)]) -> R<()> {
        check_keys(o, &["name", "levelParams", "type", "value", "isUnsafe", "all"], "opaque")?;
        let name = self.name_ref(t, field(o, "name"))?;
        let uparams = self.name_list(t, field(o, "levelParams"), "opaque.levelParams")?;
        let ty = self.expr_ref(t, field(o, "type"))?;
        let value = self.expr_ref(t, field(o, "value"))?;
        let unsafe_ = as_bool(field(o, "isUnsafe"), "opaque.isUnsafe")?;
        let _ = self.name_list(t, field(o, "all"), "opaque.all")?;
        self.take_opaque(t, name, uparams, ty, value, unsafe_)
    }

    fn read_quot(&mut self, t: &mut Tables, o: &[(String, Json)]) -> R<()> {
        check_keys(o, &["name", "levelParams", "type", "kind"], "quot")?;
        let name = self.name_ref(t, field(o, "name"))?;
        let uparams = self.name_list(t, field(o, "levelParams"), "quot.levelParams")?;
        let ty = self.expr_ref(t, field(o, "type"))?;
        let kind = match as_str(field(o, "kind"), "quot.kind")? {
            "type" => QuotKind::Type,
            "ctor" => QuotKind::Mk,
            "lift" => QuotKind::Lift,
            "ind" => QuotKind::Ind,
            s => return reject(format!("quot.kind: {s}")),
        };
        self.take_quot(t, name, uparams, ty, kind)
    }

    fn read_inductive(&mut self, t: &mut Tables, o: &[(String, Json)]) -> R<()> {
        check_keys(o, &["types", "ctors", "recs"], "inductive")?;
        let types_j = as_arr(field(o, "types"), "inductive.types")?;
        let ctors_j = as_arr(field(o, "ctors"), "inductive.ctors")?;
        let recs_j = as_arr(field(o, "recs"), "inductive.recs")?;
        let mut unsafe_ = false;

        let mut types = Vec::with_capacity(types_j.len());
        for tj in types_j {
            let x = as_obj(tj, "inductive.types[]")?;
            let mut keys = vec![
                "name",
                "levelParams",
                "type",
                "numParams",
                "numIndices",
                "all",
                "ctors",
                "numNested",
                "isRec",
                "isUnsafe",
            ];
            if t.has_flags {
                keys.extend_from_slice(&["isImpredicative", "isK", "hasProjections", "hasEta", "hasLargeElim"]);
            } else {
                keys.push("isReflexive");
            }
            check_keys(x, &keys, "inductive.types[]")?;
            let name = self.name_ref(t, field(x, "name"))?;
            let uparams = self.name_list(t, field(x, "levelParams"), "type.levelParams")?;
            let ty = self.expr_ref(t, field(x, "type"))?;
            let num_params = as_u32(field(x, "numParams"), "type.numParams")?;
            let num_indices = as_u32(field(x, "numIndices"), "type.numIndices")?;
            let all = self.name_list(t, field(x, "all"), "type.all")?;
            let ctors = self.name_list(t, field(x, "ctors"), "type.ctors")?;
            let num_nested = as_u32(field(x, "numNested"), "type.numNested")?;
            let is_rec = as_bool(field(x, "isRec"), "type.isRec")?;
            let is_unsafe = as_bool(field(x, "isUnsafe"), "type.isUnsafe")?;
            unsafe_ |= is_unsafe;
            let flags = if t.has_flags {
                Some(Flags {
                    is_rec,
                    is_impredicative: as_bool(field(x, "isImpredicative"), "type.isImpredicative")?,
                    is_k: as_bool(field(x, "isK"), "type.isK")?,
                    has_projections: as_bool(field(x, "hasProjections"), "type.hasProjections")?,
                    has_eta: as_bool(field(x, "hasEta"), "type.hasEta")?,
                    has_large_elim: as_bool(field(x, "hasLargeElim"), "type.hasLargeElim")?,
                })
            } else {
                let _ = as_bool(field(x, "isReflexive"), "type.isReflexive")?;
                None
            };
            types.push(TypeIn { name, uparams, ty, num_params, num_indices, num_nested, ctors, all, is_rec, flags });
        }

        let mut ctors = Vec::with_capacity(ctors_j.len());
        for cj in ctors_j {
            let x = as_obj(cj, "inductive.ctors[]")?;
            check_keys(
                x,
                &["name", "levelParams", "type", "induct", "cidx", "numParams", "numFields", "isUnsafe"],
                "inductive.ctors[]",
            )?;
            let name = self.name_ref(t, field(x, "name"))?;
            let uparams = self.name_list(t, field(x, "levelParams"), "ctor.levelParams")?;
            let ty = self.expr_ref(t, field(x, "type"))?;
            let induct = self.name_ref(t, field(x, "induct"))?;
            let cidx = as_u32(field(x, "cidx"), "ctor.cidx")?;
            let num_params = as_u32(field(x, "numParams"), "ctor.numParams")?;
            let num_fields = as_u32(field(x, "numFields"), "ctor.numFields")?;
            let is_unsafe = as_bool(field(x, "isUnsafe"), "ctor.isUnsafe")?;
            unsafe_ |= is_unsafe;
            ctors.push(CtorIn { name, uparams, ty, induct, cidx, num_params, num_fields });
        }

        let mut recs = Vec::with_capacity(recs_j.len());
        for rj in recs_j {
            let x = as_obj(rj, "inductive.recs[]")?;
            check_keys(
                x,
                &[
                    "name",
                    "levelParams",
                    "type",
                    "all",
                    "numParams",
                    "numIndices",
                    "numMotives",
                    "numMinors",
                    "rules",
                    "k",
                    "isUnsafe",
                ],
                "inductive.recs[]",
            )?;
            let name = self.name_ref(t, field(x, "name"))?;
            let uparams = self.name_list(t, field(x, "levelParams"), "rec.levelParams")?;
            let ty = self.expr_ref(t, field(x, "type"))?;
            let all = self.name_list(t, field(x, "all"), "rec.all")?;
            let num_params = as_u32(field(x, "numParams"), "rec.numParams")?;
            let num_indices = as_u32(field(x, "numIndices"), "rec.numIndices")?;
            let num_motives = as_u32(field(x, "numMotives"), "rec.numMotives")?;
            let num_minors = as_u32(field(x, "numMinors"), "rec.numMinors")?;
            let k = as_bool(field(x, "k"), "rec.k")?;
            let is_unsafe = as_bool(field(x, "isUnsafe"), "rec.isUnsafe")?;
            unsafe_ |= is_unsafe;
            let rules_j = as_arr(field(x, "rules"), "rec.rules")?;
            let mut rules = Vec::with_capacity(rules_j.len());
            for rule_j in rules_j {
                let r = as_obj(rule_j, "rule")?;
                check_keys(r, &["ctor", "nfields", "rhs"], "rule")?;
                let ctor = self.name_ref(t, field(r, "ctor"))?;
                let num_fields = as_u32(field(r, "nfields"), "rule.nfields")?;
                let rhs = self.expr_ref(t, field(r, "rhs"))?;
                rules.push(Rule { ctor, num_fields, rhs });
            }
            recs.push(RecIn { name, uparams, ty, all, num_params, num_indices, num_motives, num_minors, k, rules });
        }

        let block = Block { types, ctors, recs };
        self.take_block(t, block, unsafe_)
    }

    fn read_decl_line(&mut self, t: &mut Tables, o: &[(String, Json)]) -> R<()> {
        let kinds = ["axiom", "def", "thm", "opaque", "quot", "inductive"];
        let mut k = None;
        for &x in &kinds {
            if has(o, x) {
                if k.is_some() {
                    return reject("declaration line: several kinds");
                }
                k = Some(x);
            }
        }
        let k = k.ok_or_else(|| Stop::Reject("declaration line: no kind".into()))?;
        check_keys(o, &[k], "declaration")?;
        let body = as_obj(field(o, k), k)?;
        match k {
            "axiom" => self.read_axiom(t, body),
            "def" => self.read_def(t, body),
            "thm" => self.read_thm(t, body),
            "opaque" => self.read_opaque(t, body),
            "quot" => self.read_quot(t, body),
            "inductive" => self.read_inductive(t, body),
            _ => unreachable!(),
        }
    }

    // ------------------------------------------------------------------------------- a declaration is read: check it
    pub fn take_axiom(&mut self, t: &mut Tables, name: NameId, up: Vec<NameId>, ty: ExprId, unsafe_: bool) -> R<()> {
        t.say(|| format!("axiom {name} {up:?} {ty} {unsafe_}"));
        self.take(t, "axiom", unsafe_, &[(name, up.len(), ty)], |k| k.add_axiom(name, up, ty))
    }
    pub fn take_def(
        &mut self,
        t: &mut Tables,
        name: NameId,
        up: Vec<NameId>,
        ty: ExprId,
        value: ExprId,
        hint: Hint,
        unsafe_: bool,
    ) -> R<()> {
        t.say(|| format!("def {name} {up:?} {ty} {value} {hint:?} {unsafe_}"));
        self.take(t, "def", unsafe_, &[(name, up.len(), ty)], |k| {
            k.add_def(name, up, ty, value, hint).and_then(|()| k.after_decl(name))
        })?;
        // reading alone adds nothing; the mark is for a test of the flags, as `info::make` gives it
        if SWITCHES && t.read_only {
            crate::info::inf_mut(name).hint |= crate::heap::nd(value).flags & crate::heap::F_BIG
        }
        Ok(())
    }
    pub fn take_thm(&mut self, t: &mut Tables, name: NameId, up: Vec<NameId>, ty: ExprId, value: ExprId) -> R<()> {
        t.say(|| format!("thm {name} {up:?} {ty} {value}"));
        self.take(t, "thm", false, &[(name, up.len(), ty)], |k| k.add_thm(name, up, ty, value))
    }
    pub fn take_opaque(
        &mut self,
        t: &mut Tables,
        name: NameId,
        up: Vec<NameId>,
        ty: ExprId,
        value: ExprId,
        unsafe_: bool,
    ) -> R<()> {
        t.say(|| format!("opaque {name} {up:?} {ty} {value} {unsafe_}"));
        self.take(t, "opaque", unsafe_, &[(name, up.len(), ty)], |k| k.add_opaque(name, up, ty, value))
    }
    fn take_quot(&mut self, t: &mut Tables, name: NameId, up: Vec<NameId>, ty: ExprId, kind: QuotKind) -> R<()> {
        t.say(|| format!("quot {name} {up:?} {ty} {kind:?}"));
        if t.mdata {
            return decline("a quotient constant behind `mdata`");
        }
        self.take(t, "quot", false, &[(name, up.len(), ty)], |k| k.add_quot(name, up, ty, kind))
    }
    pub fn take_block(&mut self, t: &mut Tables, b: Block, unsafe_: bool) -> R<()> {
        t.say(|| format!("inductive {b:?} {unsafe_}"));
        if t.mdata {
            return decline("an inductive type behind `mdata`");
        }
        let mut all: Vec<(NameId, usize, ExprId)> = vec![];
        if t.read_only {
            all.extend(b.types.iter().map(|x| (x.name, x.uparams.len(), x.ty)));
            all.extend(b.ctors.iter().map(|x| (x.name, x.uparams.len(), x.ty)));
            all.extend(b.recs.iter().map(|x| (x.name, x.uparams.len(), x.ty)));
        }
        let first = b.types.first().map(|x| x.name);
        let shown = if t.trace { &[(first.unwrap_or(0), 0, 0)][..] } else { &all[..] };
        self.text.lines = t.map.take();
        self.text.names = t.names.len();
        let r = self.take(t, "inductive", unsafe_, if t.read_only { &all } else { shown }, |k| {
            k.add_inductive(b)?;
            first.map_or(Ok(()), |n| k.after_decl(n))
        });
        t.map = self.text.lines.take();
        if !unsafe_ && !t.again {
            self.new_block()
        }
        r
    }
    /// The declaration's line is read: bring its nodes up to date, then check it. `names`: name, number of level
    /// parameters, type.
    #[inline]
    fn take(
        &mut self,
        t: &mut Tables,
        kind: &str,
        unsafe_: bool,
        names: &[(NameId, usize, ExprId)],
        check: impl FnOnce(&mut Kernel) -> R<()>,
    ) -> R<()> {
        if !self.new_nodes() {
            t.again = true;
            return Ok(());
        }
        t.ndecl += 1;
        self.depth = 0;
        self.steps = 0;
        if unsafe_ {
            t.unsafe_seen = true;
            return Ok(());
        }
        if t.read_only {
            for &(n, nup, ty) in names {
                let i = crate::info::inf_mut(n);
                if i.kind == crate::info::K_NONE {
                    (i.kind, i.nup, i.ty) = (crate::info::K_INERT, nup as u32, ty)
                }
            }
            return Ok(());
        }
        if t.trace {
            return self.traced(t, kind, names.first().map_or(0, |x| x.0), check);
        }
        let r = check(self);
        self.end_decl(r.is_ok());
        r
    }
    #[cold]
    fn traced(&mut self, t: &Tables, kind: &str, name: NameId, check: impl FnOnce(&mut Kernel) -> R<()>) -> R<()> {
        let (line, name, t0) = (t.line(self) - 1, self.nm.show(name), std::time::Instant::now());
        eprintln!("TRACE line {line} {kind} {name}");
        let r = check(self);
        self.end_decl(r.is_ok());
        if t0.elapsed().as_millis() > 100 {
            eprintln!("TRACE SLOW {} ms line {line} {name}", t0.elapsed().as_millis());
        }
        match &r {
            Err(Stop::Reject(m)) => eprintln!("TRACE FAIL line {line} {kind} {name}: reject: {m}"),
            Err(Stop::Decline(m)) => eprintln!("TRACE FAIL line {line} {kind} {name}: decline: {m}"),
            Ok(()) => {}
        }
        r
    }

    // ------------------------------------------------------------------------------------------ the file
    /// The plain reader: it alone may refuse a line.
    #[cold]
    #[inline(never)]
    fn read_line(&mut self, t: &mut Tables, line: &[u8]) -> R<()> {
        let j = json::parse(line).map_err(Stop::Reject)?;
        let o = as_obj(&j, "line")?;
        let first = t.first;
        t.first = false;
        if first && !has(o, "meta") {
            return decline("the first line is not `meta`: no export");
        }
        if has(o, "ie") {
            self.ex.reading = true;
            let r = self.read_expr_line(t, o);
            self.ex.reading = false;
            r
        } else if has(o, "in") {
            self.read_name_line(t, o)
        } else if has(o, "il") {
            self.read_level_line(t, o)
        } else if has(o, "meta") {
            if !first {
                return reject("meta is not the first line");
            }
            self.read_meta(t, o)
        } else if ["axiom", "def", "thm", "opaque", "quot", "inductive"].iter().any(|k| has(o, k)) {
            self.read_decl_line(t, o)
        } else {
            decline("unknown line kind")
        }
    }
    /// The first line that repeats an expression of an earlier line, or takes an `mdata` for the expression in it: back
    /// to the last declaration, and from there on every node is looked up before it is made (`Tables::map`).
    #[cold]
    fn read_again(&mut self, t: &mut Tables, w: &mut Window) -> R<()> {
        let (place, names, levels) = t.block;
        let first = self.facts.done.max(crate::heap::id_of(1));
        self.ex.drop_file(first);
        self.facts.unknown = 0;
        self.ex.dedup = true;
        t.names.truncate(names);
        self.lv.lines_back(&t.levels[levels..]);
        t.levels.truncate(levels);
        t.map = Some(crate::heap::ids(crate::heap::id_of(1), first).collect());
        t.again = false;
        if place == 0 {
            (t.first, t.meta) = (true, false)
        }
        w.seek(place)
    }

    /// Read the whole file line by line, check every declaration when its line comes. Ok(()): everything is accepted.
    pub fn check_file(&mut self, file: std::fs::File) -> R<()> {
        let bytes = file.metadata().map_or(0, |m| m.len() as usize);
        self.nm.room(bytes);
        let on = |v: &str| SWITCHES && std::env::var(v).map(|v| v != "0").unwrap_or(false);
        let read_only = on("LKE_READ_ONLY");
        let mut t = Tables {
            has_flags: true,
            names: FileNames::new(),
            levels: vec![0],
            map: None,
            mdata: false,
            block: (0, 1, 1),
            again: false,
            unsafe_seen: false,
            first: true,
            meta: false,
            ndecl: 0,
            trace: on("LKE_TRACE"),
            read_only,
            from: 0,
            log: (read_only && on("LKE_DUMP")).then(|| Box::new(std::io::BufWriter::new(std::io::stdout()))),
            plain: on("LKE_PLAIN") || cfg!(narrow),
            fast: Default::default(),
        };
        self.facts.alone = read_only;
        self.ex.dedup = t.plain;
        if t.plain {
            t.map = Some(vec![])
        }
        if SWITCHES && read_only {
            t.from = std::env::var("LKE_FIRST").map_or(0, |v| v.parse().expect("LKE_FIRST=n"));
        }
        if t.from != 0 {
            // as if so many had come: their records are zero, so none can be a child
            self.ex.nfile = crate::heap::id_of(t.from + 1);
            self.facts.done = self.ex.nfile;
            self.ex.ftab = 1 << 28;
            crate::engine_loop::loop_ftab(self.ex.ftab);
            if t.plain {
                t.map = Some(vec![0; t.from as usize])
            }
        }
        self.text.file = file.try_clone().ok();
        let mut w = Window::new(file);
        let r = self.read_all(&mut t, &mut w);
        if t.log.is_some() {
            self.dump(&mut t, &r)
        }
        r?;
        if t.first {
            return decline("the file has no line: nothing was exported");
        }
        if t.read_only {
            return decline(format!(
                "read only; {} template runs taken back, {} lines kept",
                t.fast.taken_back, t.fast.kept
            ));
        }
        if t.unsafe_seen {
            return decline("an unsafe or partial declaration was not added");
        }
        self.names_of_copies()
    }
    fn read_all(&mut self, t: &mut Tables, w: &mut Window) -> R<()> {
        loop {
            while w.lo < w.hi {
                let n = t.ndecl;
                if t.map.is_some() || !self.read_fast(t, w)? {
                    let line = w.at(w.lo, w.hi);
                    let end = line.iter().position(|&b| b == b'\n').unwrap_or(line.len());
                    self.read_line(t, &line[..end])?;
                    w.lo = (w.lo + end + 1).min(w.hi);
                }
                if t.again {
                    self.read_again(t, w)?;
                } else if t.ndecl != n {
                    t.block = (w.place(), t.names.len(), t.levels.len());
                }
            }
            if !w.more()? {
                return Ok(());
            }
            t.fast.slow = 0; // a place in the window that has gone
        }
    }
    /// Everything the reader made, as bytes: see `Tables::read_only`.
    #[cold]
    fn dump(&mut self, t: &mut Tables, r: &R<()>) {
        fn bytes<T>(p: *const T, n: usize) -> &'static [u8] {
            unsafe { std::slice::from_raw_parts(p as *const u8, n * std::mem::size_of::<T>()) }
        }
        let (n, from) = (self.ex.filed(), t.from as usize);
        let missing = if from == 0 { self.ex.missing() } else { 0 };
        t.say(|| format!("end {r:?} nodes {n} unknown {} not in the table {missing}", self.facts.unknown));
        let mut l = t.log.take().unwrap();
        for i in 0..t.names.len() {
            let n = *t.names.get(i).unwrap();
            let _ = writeln!(l, "n {n} {}", self.nm.show(n));
            if crate::info::inf(n).hint & crate::info::H_EARLY != 0 {
                let _ = writeln!(l, "early {i}");
            }
        }
        for i in 0..t.levels.len() {
            let _ = writeln!(l, "l {} {:?}", t.levels[i], self.lv.get(t.levels[i]));
        }
        let used = crate::heap::ids(crate::heap::id_of(t.from + 1), self.ex.nfile)
            .map(crate::heap::nd)
            .filter(|r| r.tag == crate::heap::CONST)
            .map(|r| r.b)
            .max()
            .unwrap_or(0);
        for i in 0..=used {
            let _ = writeln!(l, "s {:?}", self.lv.list(i));
        }
        for i in 0..self.facts.lp.len() {
            let _ = writeln!(l, "p {:?}", self.facts.lp.get(i as u32));
        }
        for s in &self.ex.strs {
            let _ = writeln!(l, "t {s:?}");
        }
        for b in &self.ex.bigs {
            let _ = writeln!(l, "b {}", b.to_decimal());
        }
        let _ = l.write_all(bytes(crate::heap::NODES.wrapping_add(from), n + 1 - from));
        let _ = l.write_all(bytes(crate::heap::LPSETS.wrapping_add(from), n + 1 - from));
        let _ = l.flush();
    }
}
