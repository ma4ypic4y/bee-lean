//! What the hot modules need of a constant: one 64-byte record a name, at a fixed address, filled when the declaration
//! is accepted (`Env::add`). `kind == K_NONE`: the constant is not visible.
use crate::env::{Decl, Hint, Kind, QuotKind};
use crate::heap::{behind, limit, FAR, HEAP_END};
use crate::kernel::*;

pub const K_NONE: u8 = 0;
pub const K_INERT: u8 = 1; // axiom, theorem, opaque, `Quot`: never moves
pub const K_DEF: u8 = 2;
pub const K_IND: u8 = 3;
pub const K_CTOR: u8 = 4;
pub const K_REC: u8 = 5;
pub const K_QMK: u8 = 6;
pub const K_LIFT: u8 = 7;
pub const K_QIND: u8 = 8;

// flags of an inductive type; of a recursor I_K, and I_ETA when its inductive type has eta (so e_iota tests one byte)
pub const I_REC: u8 = 1;
pub const I_PROP: u8 = 2; // is_impredicative
pub const I_K: u8 = 4;
pub const I_PROJ: u8 = 8;
pub const I_ETA: u8 = 16;
pub const I_LARGE: u8 = 32;
/// K_DEF, K_CTOR: the name is `Nat.succ` or `Nat.add` (set by `e_known`; the flags of those kinds are otherwise 0)
pub const I_SHOW: u8 = 64;

/// In `hint` of a name that is not declared (`K_NONE`): a node of the file was made of it (`early`). That node has no
/// F_BIG and gets none later, so whoever declares the name must know. `Env::add` reads it before it writes the record.
pub const H_EARLY: u8 = 8;

#[derive(Clone, Copy, Default)]
#[repr(C, align(64))]
pub struct Info {
    pub kind: u8,
    // native operation as `Op as u8 + 1`, 0: none. Set by `prelude` when the operation is verified, never by name
    pub op: u8,
    pub flags: u8,
    /// which of the lazily made fields below are there (S_*); they are made by the module that needs them first
    pub seen: u8,
    pub nlam: u8,   // K_DEF, S_LOOK: lambdas in front of `body`; NLAM_MAX: too many, look at the value
    /// K_DEF: 0 opaque, 1 regular, 2 abbreviation. And F_BIG, on any kind: its nodes get that flag. It must stand before
    /// the first of them is read. The reader's loop takes the byte from here (`LKE_CONST`).
    pub hint: u8,
    pub arity: u16, // S_TELE: manifest Pis of the type, at most ARITY_MAX
    pub ty: u32,
    pub value: u32,
    pub body: u32, // S_LOOK: the value without its leading lambdas
    pub up: u32,   // list of the level parameters: `Levels::params_id`

    // K_DEF: 0 opaque, h + 1 regular, u32::MAX abbreviation. Steers the order of unfolding, nothing else
    pub height: u32,
    pub ind: u32, // K_CTOR: its type; K_REC: the type of the major premise; K_IND: its first constructor; without one (nm = 0) it is 0, which is a name, too
    pub rules: u32, // K_REC: first of `nrules` entries of `Env::rules`
    pub nrules: u16,
    pub cidx: u16,
    pub np: u16,    // K_IND, K_CTOR, K_REC, K_QMK: parameters
    pub nf: u16,    // K_CTOR, K_QMK: fields
    pub ni: u16,    // K_IND, K_REC: indices
    pub nm: u16,    // K_REC: motives + minors; K_IND: number of constructors
    pub pmask: u64, // S_TELE: bit i: argument i is a proof whatever the levels are (conditions 15, 35)
    pub psort: u32, // S_TELE: the level l such that the type ends in something of type `Sort l`
    pub nup: u32,   // number of level parameters
}
impl Info {
    /// An operation on numbers, or a definition that is an abbreviation and not known to end in something else than a
    /// constant or an argument (S_OTHER). The fields are read in one go.
    #[inline(always)]
    pub fn computed(&self) -> bool {
        const MASK: u64 = 0xff << 8 * std::mem::offset_of!(Info, op) | 2 << 8 * std::mem::offset_of!(Info, hint);
        const _: () = assert!(std::mem::offset_of!(Info, hint) < 8 && std::mem::offset_of!(Info, op) < 8);
        const OTHER: u64 = (S_OTHER as u64) << 8 * std::mem::offset_of!(Info, seen);
        // the record is 64 bytes at a multiple of 64
        let w = unsafe { *(self as *const Info as *const u64) };
        w & MASK != 0 && w & OTHER == 0
    }
}
// The bits of `Info::seen`: 1 S_TELE, 2 S_OPEN, 4 S_LOOK, 8 S_VIS, 16 S_OTHER, 32 S_TELE_REC, 64 S_PROJFN, 128 S_NOPROP: all in use.
/// The engine has looked at the value of the definition (`look_def_slow`): `nlam` and `body` are there.
pub const S_LOOK: u8 = 4;
/// With S_LOOK: the body shows its head: no projection, recursor or operation stands there.
pub const S_VIS: u8 = 8;
/// With S_LOOK: 1 <= nlam < OPEN and no node of the body is wide, so the definition opens in one step (114).
pub const S_OPEN: u8 = 2;
/// With S_OPEN: the value is a projection function, `fun x1 .. xn => xv.i`.
pub const S_PROJFN: u8 = 64;
/// The type ends in a sort, a variable's application or the like: what it gives is no number and no boolean. Set by
/// `computes`.
pub const S_OTHER: u8 = 16;
pub const S_TELE: u8 = 1;
/// `arity`, `pmask` and `psort` are there, and it is a recursor, `Quot.lift` or `Quot.ind`: S_TELE is not set, so that the
/// comparisons in machine code give their pairs to the plain version (`rec_first` in walk_eq.rs; `e_probe` with its budget).
pub const S_TELE_REC: u8 = 32;
/// S_TELE is set, `psort` is never zero (`e_zk` = 2), and `arity < NARGS_MAX`: a spine of at most `arity` arguments is no
/// proof. Set the first time somebody asks `e_zk(psort)`; it dies with the record (`Env::remove`, `Env::add`).
pub const S_NOPROP: u8 = 128;

/// K_REC: the recursor has K or eta and one rule: `e_iota` takes its rare way (one byte test).
pub const I_RARE: u8 = 128;

/// `Info::nlam` and `Info::arity` when they are full: "so many or more". Small in the narrow build, see
/// `heap::NARGS_MAX`.
pub const NLAM_MAX: u8 = if cfg!(narrow) { 2 } else { u8::MAX };
pub const ARITY_MAX: u32 = if cfg!(narrow) { 3 } else { 65535 };
pub const NAMES_MAX: usize = if cfg!(tiny) { 1 << 15 } else { 1 << 26 }; // `Names` makes no more
pub const INFOS: *mut Info = HEAP_END as *mut Info;
pub const INFO_END: usize = behind(HEAP_END + NAMES_MAX * 64, FAR);

#[inline(always)]
pub fn inf(name: NameId) -> &'static Info {
    debug_assert!((name as usize) < NAMES_MAX);
    unsafe { &*INFOS.add(name as usize) }
}
#[inline(always)]
pub fn inf_mut(name: NameId) -> &'static mut Info {
    unsafe { &mut *INFOS.add(name as usize) }
}

/// A node of the file is made of this name. Two places make them: `put_file`, and `Run::constant`, to which the reader's
/// loop leaves every name that is not declared.
#[inline(always)]
pub fn early(name: NameId) {
    let i = inf_mut(name);
    if i.kind == K_NONE {
        i.hint |= H_EARLY
    }
}

fn small(n: u32) -> u16 {
    if n > 60_000 {
        limit("a constant with too many parts")
    }
    n as u16
}
/// The record of a declaration. `up`: its interned parameter list. The rules of a recursor go to the end of `rules`.
pub fn make(d: &Decl, up: u32, rules: &mut Vec<[u32; 3]>, first_ctor: Option<NameId>) -> Info {
    if d.name as usize >= NAMES_MAX {
        limit("too many names")
    }
    let mut i = Info { ty: d.ty, up, nup: d.uparams.len() as u32, ..Info::default() };
    match &d.kind {
        Kind::Axiom | Kind::Thm | Kind::Opaque | Kind::Quot(QuotKind::Type) => i.kind = K_INERT,
        Kind::Quot(QuotKind::Mk) => {
            i.kind = K_QMK;
            i.np = 2;
            i.nf = 1
        }
        Kind::Quot(QuotKind::Lift) => i.kind = K_LIFT,
        Kind::Quot(QuotKind::Ind) => i.kind = K_QIND,
        Kind::Def { value, hint } => {
            i.kind = K_DEF;
            i.value = *value;
            (i.hint, i.height) = match hint {
                Hint::Opaque => (0, 0),
                Hint::Regular(h) => (1, h.saturating_add(1).min(u32::MAX - 1)),
                Hint::Abbrev => (2, u32::MAX),
            };
            i.hint |= crate::heap::nd(*value).flags & crate::heap::F_BIG;
        }
        Kind::Induct(t) => {
            i.kind = K_IND;
            let f = &t.flags;
            for (on, bit) in [
                (f.is_rec, I_REC),
                (f.is_impredicative, I_PROP),
                (f.is_k, I_K),
                (f.has_projections, I_PROJ),
                (f.has_eta, I_ETA),
                (f.has_large_elim, I_LARGE),
            ] {
                if on {
                    i.flags |= bit
                }
            }
            i.np = small(t.num_params);
            i.ni = small(t.num_indices);
            i.nm = small(t.ctors.len() as u32);
            i.ind = first_ctor.unwrap_or(0);
        }
        Kind::Ctor(c) => {
            i.kind = K_CTOR;
            i.ind = c.induct;
            i.cidx = small(c.cidx);
            i.np = small(c.num_params);
            i.nf = small(c.num_fields);
        }
        Kind::Rec(r) => {
            i.kind = K_REC;
            // I_ETA on a recursor says that its inductive type has eta: the type is declared before its recursors
            let major = inf(r.major);
            let eta = major.kind == K_IND && major.flags & I_ETA != 0;
            i.flags = (if r.k { I_K } else { 0 })
                | if eta { I_ETA } else { 0 }
                | if (r.k || eta) && r.rules.len() == 1 { I_RARE } else { 0 };
            i.ind = r.major;
            i.np = small(r.num_params);
            i.ni = small(r.num_indices);
            i.nm = small(r.num_motives + r.num_minors);
            i.rules = rules.len() as u32;
            i.nrules = small(r.rules.len() as u32);
            for x in &r.rules {
                rules.push([x.ctor, x.num_fields, x.rhs])
            }
        }
    }
    i
}
