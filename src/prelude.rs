//! What the kernel computes natively, and the proof that the file's own definitions mean the same.
//!
//! The kernel reduces `Nat.succ`, the binary `Nat` operations and two `ByteArray` operations on literals without
//! looking at the file's definitions. That is sound only if the file's definitions compute the same arithmetic. This
//! module verifies, as each declaration arrives, the shape of the types the literals rest on and the defining equations
//! (or, where the recursion is by fuel / well-founded recursion and no equation with free variables reduces, the exact
//! terms of Lean's own definitions, 4.34.1 and 4.38.0-rc1, embedded in `prelude/ops_data.txt`) of each operation before
//! putting it in `pre.ops`. A failed check leaves the operation out: it is then merely slow, never wrong.
use crate::env::{Flags, Kind};
use crate::kernel::*;
use crate::level::LNode;
use crate::nat::Nat;
use std::collections::HashMap;

/// The operations on `Nat` literals (all binary but `Succ`), and two on byte array literals.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Op {
    Succ,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Gcd,
    Beq,
    Ble,
    Land,
    Lor,
    Xor,
    ShiftLeft,
    ShiftRight,
    Pow,
    BytesSize,
    BytesGet,
}

/// Names the kernel knows, interned once by `Kernel::init_prelude`, and what has been verified so far.
#[derive(Default)]
pub struct Prelude {
    pub nat: NameId,
    pub nat_zero: NameId,
    pub nat_succ: NameId,
    pub bool_: NameId,
    pub bool_true: NameId,
    pub bool_false: NameId,
    pub string: NameId,
    pub string_mk: NameId, // String.ofByteArray
    pub byte_array: NameId,
    pub byte_array_mk: NameId,
    pub array: NameId,
    pub array_mk: NameId,
    pub list: NameId,
    pub list_nil: NameId,
    pub list_cons: NameId,
    pub uint8: NameId,
    pub uint8_of_nat: NameId,
    pub char: NameId,
    pub eq: NameId,
    pub lt: NameId,
    pub inst_lt_nat: NameId,
    pub hpow: NameId,
    pub inst_hpow: NameId,
    pub inst_pow_nat: NameId,
    pub inst_nat_pow_nat: NameId,
    pub list_utf8_encode: NameId,
    pub is_valid_utf8_intro: NameId,
    /// `Nat` is declared exactly as in Lean: only then may a numeral literal occur or be made
    pub nat_ok: bool,
    /// `Bool` is declared exactly as in Lean (false first): needed by beq and ble
    pub bool_ok: bool,
    /// String literals may occur: `String`, `ByteArray`, `Array`, `List`, `UInt8` ... are exactly Lean's
    pub string_ok: bool,
    /// ByteArray literals may occur
    pub bytes_ok: bool,
    /// Fin, BitVec and ByteArray.IsValidUTF8 have their genuine shapes
    pub fin_ok: bool,
    pub bit_vec_ok: bool,
    pub is_valid_utf8_ok: bool,
    /// a shape check could not judge because a constant below it is not declared under its exact name
    pub unknown: bool,
    /// verified native operations: name of the constant -> operation
    pub ops: IdMap<NameId, Op>,
    /// definitions with the name of a native operation that are not shown to be Lean's: Lean's kernel computes them all the
    /// same. No declaration may speak of one (`asks`)
    pub waits: Vec<NameId>,
    /// a declaration spoke of one of them
    spoken: bool,

    // Names used by the shape and equation checks.
    uint8_of_bitvec: NameId,
    bit_vec: NameId,
    of_nat_of_nat: NameId,
    inst_of_nat_nat: NameId,
    byte_array_is_valid_utf8: NameId,
    nat_add: NameId,
    nat_sub: NameId,
    pub nat_mul: NameId,
    nat_div: NameId,
    nat_mod: NameId,
    nat_gcd: NameId,
    nat_beq: NameId,
    nat_ble: NameId,
    nat_land: NameId,
    nat_lor: NameId,
    nat_xor: NameId,
    nat_shift_left: NameId,
    nat_shift_right: NameId,
    nat_pow: NameId,
    nat_lt: NameId,
    nat_pred: NameId,
    byte_array_size: NameId,
    byte_array_get: NameId,
    byte_array_get_go: NameId,
    byte_array_data: NameId,
    array_size: NameId,
    array_to_list: NameId,
    list_length: NameId,
    bit_vec_to_nat: NameId,
    bit_vec_to_fin: NameId,
    bit_vec_of_nat: NameId,
    bit_vec_of_fin: NameId,
    bit_vec_of_nat_proof: NameId,
    uint8_to_bit_vec: NameId,
    fin: NameId,
    fin_val: NameId,
    fin_mk: NameId,
    fin_internal_of_nat: NameId,
    nat_mod_lt: NameId,
    /// The operations that Lean's kernel computes by these names, whatever stands under them in the file.
    by_name: Vec<NameId>,
    /// `optParam` and its like, with the number of arguments, and whether the file declares it as Lean does: Lean's kernel takes
    /// them off the types of parameters and fields by their names when it derives a recursor.
    taken_off: Vec<(NameId, u32, bool)>,
    /// largest name id interned by `init_prelude`; `after_decl` returns at once for anything larger
    watch_max: NameId,
    /// constants compared with ops_data.txt, and whether they and all they mention are Lean's (`known_shape`)
    known: HashMap<NameId, bool>,
    /// ops_data.txt, read when it is first needed
    shapes: Shapes<'static>,
    // Shapes of the types behind String and ByteArray literals.
    list_ok: bool,
    array_ok: bool,
    uint8_ok: bool,
    /// ByteArray and all below it
    bytearray_ok: bool,
    uint8_of_nat_ok: bool,
    /// ByteArray is declared and UInt8.ofNat is not yet
    waiting: bool,
    /// some constant below a literal could not be judged
    unjudged: bool,
    string_shape_ok: bool,
}

/// Lean's own terms for the types with literals (`String`, `ByteArray`), for the operations whose recursion is by fuel
/// or well-founded recursion (`Nat.div`, `Nat.mod`, `Nat.gcd`, `Nat.land`, `Nat.lor`, `Nat.xor`) and for everything
/// their terms mention except theorems: for each constant every shape it has in Lean 4.34.0-rc2 to 4.38.0-rc1, with the
/// reason why a second shape computes the same. Also the terms of the other operations' helpers, a fallback when their
/// equations do not go through. Written by a program from Lean's own exports; the file's header says how to read it.
const OPS_DATA: &str = include_str!("prelude/ops_data.txt");

struct DataBlock<'a> {
    is_ind: bool,
    header: Vec<&'a str>,
    body: Vec<&'a str>,
}

type Shapes<'a> = HashMap<&'a str, Vec<DataBlock<'a>>>;

fn parse_blocks(text: &str) -> Shapes<'_> {
    let mut blocks: Shapes = HashMap::new();
    let mut cur = "";
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let is_ind = line.starts_with("IND ");
        if is_ind || line.starts_with("DEF ") {
            let header: Vec<&str> = line[4..].split_whitespace().collect();
            cur = header.first().copied().unwrap_or("");
            blocks.entry(cur).or_default().push(DataBlock { is_ind, header, body: Vec::new() });
        } else if let Some(b) = blocks.get_mut(cur).and_then(|v| v.last_mut()) {
            b.body.push(line);
        }
    }
    blocks
}

fn debug_prelude() -> bool {
    crate::read::SWITCHES && std::env::var_os("LKE_DEBUG_PRELUDE").is_some()
}

impl Kernel {
    /// Intern the names above. Called once by `main` before the first line.
    pub fn init_prelude(&mut self) {
        let mut p = Prelude::default();
        p.nat = self.nm.dotted("Nat");
        p.nat_zero = self.nm.dotted("Nat.zero");
        p.nat_succ = self.nm.dotted("Nat.succ");
        p.bool_ = self.nm.dotted("Bool");
        p.bool_true = self.nm.dotted("Bool.true");
        p.bool_false = self.nm.dotted("Bool.false");
        p.string = self.nm.dotted("String");
        p.string_mk = self.nm.dotted("String.ofByteArray");
        p.byte_array = self.nm.dotted("ByteArray");
        p.byte_array_mk = self.nm.dotted("ByteArray.mk");
        p.array = self.nm.dotted("Array");
        p.array_mk = self.nm.dotted("Array.mk");
        p.list = self.nm.dotted("List");
        p.list_nil = self.nm.dotted("List.nil");
        p.list_cons = self.nm.dotted("List.cons");
        p.uint8 = self.nm.dotted("UInt8");
        p.uint8_of_nat = self.nm.dotted("UInt8.ofNat");
        p.char = self.nm.dotted("Char");
        p.eq = self.nm.dotted("Eq");
        p.lt = self.nm.dotted("LT.lt");
        p.inst_lt_nat = self.nm.dotted("instLTNat");
        p.hpow = self.nm.dotted("HPow.hPow");
        p.inst_hpow = self.nm.dotted("instHPow");
        p.inst_pow_nat = self.nm.dotted("instPowNat");
        p.inst_nat_pow_nat = self.nm.dotted("instNatPowNat");
        p.list_utf8_encode = self.nm.dotted("List.utf8Encode");
        p.is_valid_utf8_intro = self.nm.dotted("ByteArray.IsValidUTF8.intro");
        p.uint8_of_bitvec = self.nm.dotted("UInt8.ofBitVec");
        p.bit_vec = self.nm.dotted("BitVec");
        p.of_nat_of_nat = self.nm.dotted("OfNat.ofNat");
        p.inst_of_nat_nat = self.nm.dotted("instOfNatNat");
        p.byte_array_is_valid_utf8 = self.nm.dotted("ByteArray.IsValidUTF8");
        p.nat_add = self.nm.dotted("Nat.add");
        p.nat_sub = self.nm.dotted("Nat.sub");
        p.nat_mul = self.nm.dotted("Nat.mul");
        p.nat_div = self.nm.dotted("Nat.div");
        p.nat_mod = self.nm.dotted("Nat.mod");
        p.nat_gcd = self.nm.dotted("Nat.gcd");
        p.nat_beq = self.nm.dotted("Nat.beq");
        p.nat_ble = self.nm.dotted("Nat.ble");
        p.nat_land = self.nm.dotted("Nat.land");
        p.nat_lor = self.nm.dotted("Nat.lor");
        p.nat_xor = self.nm.dotted("Nat.xor");
        p.nat_shift_left = self.nm.dotted("Nat.shiftLeft");
        p.nat_shift_right = self.nm.dotted("Nat.shiftRight");
        p.nat_pow = self.nm.dotted("Nat.pow");
        p.nat_lt = self.nm.dotted("Nat.lt");
        p.nat_pred = self.nm.dotted("Nat.pred");
        p.byte_array_size = self.nm.dotted("ByteArray.size");
        p.byte_array_get = self.nm.dotted("ByteArray.getAsNat!");
        p.byte_array_get_go = self.nm.dotted("ByteArray.getAsNat!.go");
        p.byte_array_data = self.nm.dotted("ByteArray.data");
        p.array_size = self.nm.dotted("Array.size");
        p.array_to_list = self.nm.dotted("Array.toList");
        p.list_length = self.nm.dotted("List.length");
        p.bit_vec_to_nat = self.nm.dotted("BitVec.toNat");
        p.bit_vec_to_fin = self.nm.dotted("BitVec.toFin");
        p.bit_vec_of_nat = self.nm.dotted("BitVec.ofNat");
        p.bit_vec_of_fin = self.nm.dotted("BitVec.ofFin");
        p.bit_vec_of_nat_proof = self.nm.dotted("BitVec.ofNat._proof_1");
        p.uint8_to_bit_vec = self.nm.dotted("UInt8.toBitVec");
        p.fin = self.nm.dotted("Fin");
        p.fin_val = self.nm.dotted("Fin.val");
        p.fin_mk = self.nm.dotted("Fin.mk");
        p.fin_internal_of_nat = self.nm.dotted("Fin.Internal.ofNat");
        p.nat_mod_lt = self.nm.dotted("Nat.mod_lt");
        for (n, args) in [("optParam", 2), ("autoParam", 2), ("outParam", 1), ("semiOutParam", 1)] {
            p.taken_off.push((self.nm.dotted(n), args, false))
        }
        p.by_name = vec![
            p.nat_add,
            p.nat_sub,
            p.nat_mul,
            p.nat_div,
            p.nat_mod,
            p.nat_gcd,
            p.nat_beq,
            p.nat_ble,
            p.nat_land,
            p.nat_lor,
            p.nat_xor,
            p.nat_shift_left,
            p.nat_shift_right,
            p.nat_pow,
            p.byte_array_size,
            p.byte_array_get,
        ];
        // Every name above was interned in this call; anything the file declares later has a larger id.
        let mut max = 0u32;
        for n in [
            p.nat,
            p.nat_zero,
            p.nat_succ,
            p.bool_,
            p.bool_true,
            p.bool_false,
            p.string,
            p.string_mk,
            p.byte_array,
            p.byte_array_mk,
            p.array,
            p.array_mk,
            p.list,
            p.list_nil,
            p.list_cons,
            p.uint8,
            p.uint8_of_nat,
            p.uint8_of_bitvec,
            p.bit_vec,
            p.of_nat_of_nat,
            p.inst_of_nat_nat,
            p.char,
            p.eq,
            p.lt,
            p.inst_lt_nat,
            p.hpow,
            p.inst_hpow,
            p.inst_pow_nat,
            p.inst_nat_pow_nat,
            p.list_utf8_encode,
            p.is_valid_utf8_intro,
            p.byte_array_is_valid_utf8,
            p.nat_add,
            p.nat_sub,
            p.nat_mul,
            p.nat_div,
            p.nat_mod,
            p.nat_gcd,
            p.nat_beq,
            p.nat_ble,
            p.nat_land,
            p.nat_lor,
            p.nat_xor,
            p.nat_shift_left,
            p.nat_shift_right,
            p.nat_pow,
            p.nat_lt,
            p.nat_pred,
            p.byte_array_size,
            p.byte_array_get,
            p.byte_array_get_go,
            p.byte_array_data,
            p.array_size,
            p.array_to_list,
            p.list_length,
            p.bit_vec_to_nat,
            p.bit_vec_to_fin,
            p.bit_vec_of_nat,
            p.bit_vec_of_fin,
            p.bit_vec_of_nat_proof,
            p.uint8_to_bit_vec,
            p.fin,
            p.fin_val,
            p.fin_mk,
            p.fin_internal_of_nat,
            p.nat_mod_lt,
        ] {
            if n > max {
                max = n;
            }
        }
        for x in &p.taken_off {
            max = max.max(x.0)
        }
        p.watch_max = max;
        self.pre = p;
    }

    /// Called after every accepted declaration (a definition or an inductive block) with its name (the first type of a
    /// block): if it is one the kernel knows, verify it and set the flags and `ops`. If it is not what Lean declares,
    /// nothing is switched on and nothing fails here: a literal, or a computation, is then simply not available.
    pub fn after_decl(&mut self, name: NameId) -> R<()> {
        if name > self.pre.watch_max {
            return Ok(());
        }
        let p = &self.pre;
        if name == p.nat {
            let ok = self.check_nat(name);
            self.report(name, ok, "nat_ok");
        } else if name == p.bool_ {
            let ok = self.check_bool(name);
            self.report(name, ok, "bool_ok");
        } else if name == p.list {
            let ok = self.check_list(name);
            self.pre.list_ok = ok;
            self.update_string_bytes();
            self.report(name, ok, "list_ok");
        } else if name == p.array {
            let ok = self.check_array(name);
            self.pre.array_ok = ok;
            self.update_string_bytes();
            self.report(name, ok, "array_ok");
        } else if name == p.uint8 {
            let ok = self.check_uint8(name);
            self.pre.uint8_ok = ok;
            self.update_string_bytes();
            self.report(name, ok, "uint8_ok");
        } else if name == p.fin {
            let ok = self.check_fin(name);
            self.pre.fin_ok = ok;
            self.update_string_bytes();
            self.report(name, ok, "fin_ok");
        } else if name == p.bit_vec {
            let ok = self.check_bit_vec(name);
            self.pre.bit_vec_ok = ok;
            self.update_string_bytes();
            self.report(name, ok, "bit_vec_ok");
        } else if name == p.byte_array_is_valid_utf8 {
            let ok = self.check_is_valid_utf8(name);
            self.pre.is_valid_utf8_ok = ok;
            self.update_string_bytes();
            self.report(name, ok, "is_valid_utf8_ok");
        } else if name == p.byte_array {
            let p = &self.pre;
            let parts = p.list_ok && p.array_ok && p.uint8_ok && p.fin_ok && p.bit_vec_ok;
            let ok = self.check_byte_array(name) && parts && self.known_root("ByteArray");
            self.pre.bytearray_ok = ok;
            self.check_byte_literals();
            self.report(name, ok, "bytearray_ok");
        } else if name == p.uint8_of_nat {
            self.check_byte_literals();
        } else if name == p.string {
            let ok =
                self.check_string(name) && self.pre.bytes_ok && self.pre.is_valid_utf8_ok && self.known_root("String");
            self.pre.string_shape_ok = ok;
            self.update_string_bytes();
            self.report(name, ok, "string_ok");
        } else if name == p.nat_add {
            let ok = self.check_add(name);
            self.enable(name, Op::Add, ok);
        } else if name == p.nat_sub {
            let ok = self.check_sub(name);
            self.enable(name, Op::Sub, ok);
        } else if name == p.nat_mul {
            let ok = self.check_mul(name);
            self.enable(name, Op::Mul, ok);
        } else if name == p.nat_div {
            let ok = self.check_data_op(
                "Nat.div",
                &[(self.pre.nat_add, Op::Add), (self.pre.nat_sub, Op::Sub), (self.pre.nat_ble, Op::Ble)],
                true,
            );
            self.enable(name, Op::Div, ok);
        } else if name == p.nat_mod {
            let ok = self.check_data_op(
                "Nat.mod",
                &[(self.pre.nat_add, Op::Add), (self.pre.nat_sub, Op::Sub), (self.pre.nat_ble, Op::Ble)],
                true,
            );
            self.enable(name, Op::Mod, ok);
        } else if name == p.nat_gcd {
            let ok = self.check_data_op(
                "Nat.gcd",
                &[
                    (self.pre.nat_add, Op::Add),
                    (self.pre.nat_sub, Op::Sub),
                    (self.pre.nat_ble, Op::Ble),
                    (self.pre.nat_beq, Op::Beq),
                    (self.pre.nat_mod, Op::Mod),
                ],
                true,
            );
            self.enable(name, Op::Gcd, ok);
        } else if name == p.nat_beq {
            let ok = self.check_beq(name);
            self.enable(name, Op::Beq, ok);
        } else if name == p.nat_ble {
            let ok = self.check_ble(name);
            self.enable(name, Op::Ble, ok);
        } else if name == p.nat_land {
            let ok = self.check_data_op(
                "Nat.land",
                &[
                    (self.pre.nat_add, Op::Add),
                    (self.pre.nat_sub, Op::Sub),
                    (self.pre.nat_ble, Op::Ble),
                    (self.pre.nat_beq, Op::Beq),
                    (self.pre.nat_div, Op::Div),
                    (self.pre.nat_mod, Op::Mod),
                ],
                true,
            );
            self.enable(name, Op::Land, ok);
        } else if name == p.nat_lor {
            let ok = self.check_data_op(
                "Nat.lor",
                &[
                    (self.pre.nat_add, Op::Add),
                    (self.pre.nat_sub, Op::Sub),
                    (self.pre.nat_ble, Op::Ble),
                    (self.pre.nat_beq, Op::Beq),
                    (self.pre.nat_div, Op::Div),
                    (self.pre.nat_mod, Op::Mod),
                ],
                true,
            );
            self.enable(name, Op::Lor, ok);
        } else if name == p.nat_xor {
            let ok = self.check_data_op(
                "Nat.xor",
                &[
                    (self.pre.nat_add, Op::Add),
                    (self.pre.nat_sub, Op::Sub),
                    (self.pre.nat_ble, Op::Ble),
                    (self.pre.nat_beq, Op::Beq),
                    (self.pre.nat_div, Op::Div),
                    (self.pre.nat_mod, Op::Mod),
                ],
                true,
            );
            self.enable(name, Op::Xor, ok);
        } else if name == p.nat_shift_left {
            let ok = self.check_shift_left(name)
                || (self.pre.nat_ok
                    && self.has_op(self.pre.nat_mul, Op::Mul)
                    && self.check_data_op("Nat.shiftLeft", &[(self.pre.nat_mul, Op::Mul)], false));
            self.enable(name, Op::ShiftLeft, ok);
        } else if name == p.nat_shift_right {
            let ok = self.check_shift_right(name)
                || (self.pre.nat_ok
                    && self.pre.bool_ok
                    && self.has_op(self.pre.nat_add, Op::Add)
                    && self.has_op(self.pre.nat_sub, Op::Sub)
                    && self.has_op(self.pre.nat_ble, Op::Ble)
                    && self.has_op(self.pre.nat_div, Op::Div)
                    && self.check_data_op(
                        "Nat.shiftRight",
                        &[
                            (self.pre.nat_add, Op::Add),
                            (self.pre.nat_sub, Op::Sub),
                            (self.pre.nat_ble, Op::Ble),
                            (self.pre.nat_div, Op::Div),
                        ],
                        true,
                    ));
            self.enable(name, Op::ShiftRight, ok);
        } else if name == p.nat_pow {
            let ok = self.check_pow(name);
            self.enable(name, Op::Pow, ok);
        } else if name == p.byte_array_size {
            let ok = self.check_bytes_size(name)
                || (self.pre.bytearray_ok
                    && self.has_op(self.pre.nat_add, Op::Add)
                    && self.check_data_op("ByteArray.size", &[(self.pre.nat_add, Op::Add)], false));
            self.enable(name, Op::BytesSize, ok);
        } else if name == p.byte_array_get {
            let ok = self.check_bytes_get(name)
                // letter by letter with all below it, which may stand before `Nat.mod`, `Bool` and `UInt8.ofNat`. Those tell what
                // a literal opens into, and there is none before `bytes_ok`
                || (self.pre.bytearray_ok
                    && self.has_op(self.pre.nat_add, Op::Add)
                    && self.has_op(self.pre.nat_pow, Op::Pow)
                    && self.check_data_op(
                        "ByteArray.getAsNat!",
                        &[(self.pre.nat_add, Op::Add), (self.pre.nat_pow, Op::Pow)],
                        false,
                    ));
            self.enable(name, Op::BytesGet, ok);
        } else if let Some(i) = p.taken_off.iter().position(|x| x.0 == name) {
            self.pre.taken_off[i].2 = self.gives_first(name, self.pre.taken_off[i].1);
        }
        Ok(())
    }

    /// Is `name` a definition whose value is its first argument, of n: `fun a _ => a`?
    fn gives_first(&self, name: NameId, n: u32) -> bool {
        use crate::heap::Node as N;
        let Some(Kind::Def { value, .. }) = self.env.get(name).map(|d| &d.kind) else { return false };
        let mut v = *value;
        for _ in 0..n {
            let N::Lam(_, b) = self.node(v) else { return false };
            v = b
        }
        matches!(self.node(v), N::BVar(i) if i + 1 == n)
    }

    /// Lean's kernel goes by some names, whatever the file declares under them. What it finds then need not follow from the
    /// file's declarations, and nobody lists all the ways in which it matters. So it is asked where it cannot matter: a name counts
    /// from the moment it is shown to be Lean's; before that no declaration may speak of it. Else the run goes on, may still
    /// refuse the file, but does not accept it. This is asked at each declaration, with its type, its value, a block's types
    /// and rules: every constant that a check can meet stands in one of them.
    #[inline(always)]
    pub(crate) fn asks(&mut self, terms: &[ExprId]) {
        if !self.pre.waits.is_empty() {
            self.pre.spoken |= terms.iter().any(|&e| self.mentions(e, |n| self.pre.waits.contains(&n)))
        }
    }

    /// Asked at the end of the run: does the file declare one of the names that Lean's kernel goes by otherwise than Lean does,
    /// so that it can matter? An operation: a definition that is spoken of (`asks`), or anything that is no definition; with
    /// levels it is another constant for Lean's kernel, and so are `Nat.zero` and `Nat.succ`. `Bool.true` and `optParam` are
    /// names there, whatever their levels.
    pub fn other_name(&mut self) -> bool {
        let p = &self.pre;
        let (nat, bool_) = (p.nat, p.bool_);
        let (numbers, truth) = ([(p.nat_zero, 0), (p.nat_succ, 1)], [(p.bool_true, 0)]);
        let (numbers, truth) = (self.has_ctors(nat, &numbers), self.has_ctors(bool_, &truth));
        let p = &self.pre;
        let there = |n: NameId| self.env.get(n).is_some_and(|d| d.uparams.is_empty());
        p.spoken
            || p.by_name.iter().any(|n| there(*n) && !p.ops.contains_key(n) && !p.waits.contains(n))
            || (there(p.nat_zero) || there(p.nat_succ)) && !numbers
            || self.env.get(p.bool_true).is_some() && !truth
            || p.taken_off.iter().any(|x| !x.2 && self.env.get(x.0).is_some())
    }

    /// Is t declared as `t : Type`, without levels, and are these its constructors, of so many fields? There may be others, in any
    /// order. What Lean's kernel does by such a name follows for a constructor: x is y where `Nat.succ x` is `Nat.succ y`, a number of
    /// it is `Nat.zero` or a successor. And a closed term beside `Bool.true` is brought to its form before all else here, too, where
    /// the type is no proposition.
    fn has_ctors(&mut self, t: NameId, ctors: &[(NameId, u32)]) -> bool {
        let level = self.lv.mk(LNode::Succ(0));
        let Some(d) = self.env.get(t) else { return false };
        d.uparams.is_empty()
            && matches!(self.node(d.ty), crate::heap::Node::Sort(l) if self.lv.eq(l, level))
            && ctors.iter().all(|&(n, fields)| {
                self.env.ctor(n).is_some_and(|c| c.induct == t && c.num_params == 0 && c.num_fields == fields)
            })
    }

    fn report(&mut self, name: NameId, ok: bool, what: &str) {
        if debug_prelude() {
            if ok {
                eprintln!("prelude: {} verified ({})", self.nm.show(name), what);
            } else {
                eprintln!("prelude: {} is not Lean's ({})", self.nm.show(name), what);
            }
        }
    }

    fn enable(&mut self, name: NameId, op: Op, ok: bool) {
        if ok {
            self.pre.ops.insert(name, op);
            crate::info::inf_mut(name).op = op as u8 + 1;
            if debug_prelude() {
                eprintln!("prelude: {} -> {:?}", self.nm.show(name), op);
            }
        } else {
            self.ex.foreign = true;
            // with levels it is another constant for Lean's kernel, whatever its name
            let def = |d: &crate::env::Decl| d.uparams.is_empty() && matches!(d.kind, Kind::Def { .. });
            if self.env.get(name).is_some_and(def) {
                self.pre.waits.push(name)
            }
            if debug_prelude() {
                eprintln!("prelude: {} not verified", self.nm.show(name));
            }
        }
    }

    /// A byte array literal opens into `UInt8.ofNat n` (reduce.rs, bytes_to_array): it counts from the moment both
    /// `ByteArray` and `UInt8.ofNat` are declared, in whatever order, and compared. While the second is missing nobody
    /// can say what a literal is.
    fn check_byte_literals(&mut self) {
        let there = self.env.get(self.pre.uint8_of_nat).is_some();
        self.pre.uint8_of_nat_ok = self.pre.bytearray_ok && there && self.known_root("UInt8.ofNat");
        self.pre.waiting = self.pre.bytearray_ok && !there;
        self.update_string_bytes();
    }

    fn update_string_bytes(&mut self) {
        // the parts of ByteArray were asked when it was declared
        let bytes = self.pre.bytearray_ok && self.pre.uint8_of_nat_ok;
        self.pre.bytes_ok = bytes;
        self.pre.unknown = self.pre.unjudged || self.pre.waiting;
        self.pre.string_ok = bytes && self.pre.string_shape_ok && self.pre.is_valid_utf8_ok;
        if debug_prelude() {
            if bytes {
                eprintln!("prelude: bytes_ok");
            }
            if self.pre.string_ok {
                eprintln!("prelude: string_ok");
            }
        }
    }

    // ---- small constructors ----

    fn c0(&mut self, n: NameId) -> ExprId {
        self.mk_const(n, 0)
    }

    /// Intern a dotted name written in the data file: a component made only of digits is a Lean `Name::Num`
    /// (as in `_private.Init.Data.Nat.Gcd.0...`), anything else is `Name::Str`.
    fn dotted_lean(&mut self, s: &str) -> NameId {
        s.split('.').fold(0, |p, c| {
            if !c.is_empty() && c.bytes().all(|b| b.is_ascii_digit()) {
                if let Some(n) = Nat::from_decimal(c) {
                    return self.nm.intern(crate::name::Name::Num(p, n));
                }
            }
            self.nm.str(p, c)
        })
    }

    fn app2(&mut self, f: ExprId, a: ExprId, b: ExprId) -> ExprId {
        let t = self.mk_app(f, a);
        self.mk_app(t, b)
    }

    fn nat_ty(&mut self) -> ExprId {
        self.c0(self.pre.nat)
    }

    fn nat_bin_nat_ty(&mut self) -> ExprId {
        let nat = self.nat_ty();
        let inner = self.mk_pi(nat, nat);
        self.mk_pi(nat, inner)
    }

    fn nat_bin_bool_ty(&mut self) -> ExprId {
        let nat = self.nat_ty();
        let b = self.c0(self.pre.bool_);
        let inner = self.mk_pi(nat, b);
        self.mk_pi(nat, inner)
    }

    fn has_op(&self, n: NameId, op: Op) -> bool {
        self.pre.ops.get(&n) == Some(&op)
    }

    /// Compare the file's term with a prelude template, without reducing either term.
    /// Only the spelling of a universe may differ; level lists still match in declaration order.
    fn same_prelude_term(&mut self, a: ExprId, b: ExprId) -> bool {
        use crate::heap::Node::*;
        if a == b {
            return true;
        }
        let mut pending = vec![(a, b)];
        let mut seen = IdSet::default();
        while let Some((a, b)) = pending.pop() {
            if a == b || !seen.insert((a, b)) {
                continue;
            }
            match (self.node(a), self.node(b)) {
                (Sort(u), Sort(v)) if self.lv.eq(u, v) => {}
                (Const(n, us), Const(m, vs)) if n == m && self.lv.eq_lists(us, vs) => {}
                (App(f, x), App(g, y)) | (Lam(f, x), Lam(g, y)) | (Pi(f, x), Pi(g, y)) => {
                    pending.extend([(f, g), (x, y)]);
                }
                (Let(t, v, x), Let(s, w, y)) => pending.extend([(t, s), (v, w), (x, y)]),
                (Proj(n, i, x), Proj(m, j, y)) if (n, i) == (m, j) => pending.push((x, y)),
                (NatLit(_), NatLit(_)) if self.ex.natval(a) == self.ex.natval(b) => {}
                (BVar(i), BVar(j)) | (StrLit(i), StrLit(j)) | (BytesLit(i), BytesLit(j)) if i == j => {}
                _ => return false,
            }
        }
        true
    }

    /// The value of `name` if it is a monomorphic definition whose type is exactly `ty`.
    fn op_value(&mut self, name: NameId, ty: ExprId) -> Option<ExprId> {
        let d = self.env.get(name)?;
        if d.name != name || !d.uparams.is_empty() {
            return None;
        }
        let Kind::Def { value, .. } = &d.kind else { return None };
        let (value, dty) = (*value, d.ty);
        if self.same_prelude_term(dty, ty) {
            Some(value)
        } else {
            None
        }
    }

    /// Run `f` with fresh free variables; any error (Reject/Decline from `def_eq`) counts as "not verified".
    fn check_equations(&mut self, name: NameId, ty: ExprId, f: impl FnOnce(&mut Self) -> R<bool>) -> bool {
        if self.op_value(name, ty).is_none() {
            return false;
        }
        let d0 = self.depth;
        let r = f(self);
        self.depth = d0;
        matches!(r, Ok(true))
    }

    // ---- shapes of the types ----

    /// True if the constant is declared under its exact name; else the shape cannot be judged.
    fn need(&mut self, n: NameId) -> bool {
        if self.env.get(n).is_some() {
            true
        } else {
            self.pre.unjudged = true;
            self.pre.unknown = true;
            false
        }
    }

    /// The part of an inductive shape that needs no expression of a constructor's type.
    fn basic_shape(
        &mut self,
        name: NameId,
        nuparams: usize,
        num_params: u32,
        num_indices: u32,
        level: LevelId,
        flags: Flags,
        ty: ExprId,
        ctors: &[(NameId, u32, u32, u32)],
    ) -> bool {
        let Some(d) = self.env.get(name) else { return false };
        let dty = d.ty;
        if d.name != name || d.uparams.len() != nuparams || !self.same_prelude_term(dty, ty) {
            return false;
        }
        let Some(ind) = self.env.induct(name) else { return false };
        if ind.num_params != num_params || ind.num_indices != num_indices || ind.num_nested != 0 {
            return false;
        }
        if ind.flags != flags || !self.lv.eq(ind.level, level) {
            return false;
        }
        if ind.all.len() != 1 || ind.all[0] != name || ind.ctors.len() != ctors.len() {
            return false;
        }
        for (i, &(cn, cidx, cnp, cnf)) in ctors.iter().enumerate() {
            if ind.ctors[i] != cn {
                return false;
            }
            let Some(cd) = self.env.get(cn) else { return false };
            if cd.uparams.len() != nuparams {
                return false;
            }
            let Some(c) = self.env.ctor(cn) else { return false };
            if c.induct != name || c.cidx != cidx || c.num_params != cnp || c.num_fields != cnf {
                return false;
            }
        }
        true
    }

    fn induct_shape(
        &mut self,
        name: NameId,
        nuparams: usize,
        num_params: u32,
        num_indices: u32,
        level: LevelId,
        flags: Flags,
        ty: ExprId,
        ctors: &[(NameId, u32, u32, u32, ExprId)],
    ) -> bool {
        let Some(d) = self.env.get(name) else { return false };
        let dty = d.ty;
        if d.name != name || d.uparams.len() != nuparams || !self.same_prelude_term(dty, ty) {
            return false;
        }
        let Some(ind) = self.env.induct(name) else { return false };
        if ind.num_params != num_params || ind.num_indices != num_indices || ind.num_nested != 0 {
            return false;
        }
        if ind.flags != flags || !self.lv.eq(ind.level, level) {
            return false;
        }
        if ind.all.len() != 1 || ind.all[0] != name || ind.ctors.len() != ctors.len() {
            return false;
        }
        if ctors.iter().enumerate().any(|(i, c)| ind.ctors[i] != c.0) {
            return false;
        }
        for &(cn, cidx, cnp, cnf, cty) in ctors.iter() {
            let Some(cd) = self.env.get(cn) else { return false };
            let dty = cd.ty;
            if cd.uparams.len() != nuparams || !self.same_prelude_term(dty, cty) {
                return false;
            }
            let Some(c) = self.env.ctor(cn) else { return false };
            if c.induct != name || c.cidx != cidx || c.num_params != cnp || c.num_fields != cnf {
                return false;
            }
        }
        true
    }

    fn check_nat(&mut self, name: NameId) -> bool {
        let one = self.lv.mk(LNode::Succ(0));
        let sort1 = self.mk_sort(one);
        let nat = self.c0(self.pre.nat);
        let succ_ty = self.mk_pi(nat, nat);
        let flags = Flags {
            is_rec: true,
            is_impredicative: false,
            is_k: false,
            has_projections: false,
            has_eta: false,
            has_large_elim: true,
        };
        let ok = self.induct_shape(
            name,
            0,
            0,
            0,
            one,
            flags,
            sort1,
            &[(self.pre.nat_zero, 0, 0, 0, nat), (self.pre.nat_succ, 1, 0, 1, succ_ty)],
        );
        if ok {
            self.pre.nat_ok = true;
            self.pre.ops.insert(self.pre.nat_succ, Op::Succ);
        }
        ok
    }

    fn check_bool(&mut self, name: NameId) -> bool {
        let one = self.lv.mk(LNode::Succ(0));
        let sort1 = self.mk_sort(one);
        let b = self.c0(self.pre.bool_);
        let flags = Flags {
            is_rec: false,
            is_impredicative: false,
            is_k: false,
            has_projections: false,
            has_eta: false,
            has_large_elim: true,
        };
        let ok = self.induct_shape(
            name,
            0,
            0,
            0,
            one,
            flags,
            sort1,
            &[(self.pre.bool_false, 0, 0, 0, b), (self.pre.bool_true, 1, 0, 0, b)],
        );
        if ok {
            self.pre.bool_ok = true;
        }
        ok
    }

    fn check_list(&mut self, name: NameId) -> bool {
        let Some(d) = self.env.get(name) else { return false };
        if d.uparams.len() != 1 {
            return false;
        }
        let up = d.uparams[0];
        let u = self.lv.mk(LNode::Param(up));
        let succ_u = self.lv.mk(LNode::Succ(u));
        let sort_u = self.mk_sort(succ_u);
        let lvs = self.lv.mk_list(&[u]);
        let list_u = self.mk_const(self.pre.list, lvs);
        let ty = self.mk_pi(sort_u, sort_u);
        let b0 = self.mk_bvar(0);
        let list_b0 = self.mk_app(list_u, b0);
        let nil_ty = self.mk_pi(sort_u, list_b0);
        let b0 = self.mk_bvar(0);
        let b1 = self.mk_bvar(1);
        let list_b1 = self.mk_app(list_u, b1);
        let b2 = self.mk_bvar(2);
        let list_b2 = self.mk_app(list_u, b2);
        let tail_pi = self.mk_pi(list_b1, list_b2);
        let head_pi = self.mk_pi(b0, tail_pi);
        let cons_ty = self.mk_pi(sort_u, head_pi);
        let flags = Flags {
            is_rec: true,
            is_impredicative: false,
            is_k: false,
            has_projections: false,
            has_eta: false,
            has_large_elim: true,
        };
        let nil = self.pre.list_nil;
        let cons = self.pre.list_cons;
        self.induct_shape(name, 1, 1, 0, succ_u, flags, ty, &[(nil, 0, 1, 0, nil_ty), (cons, 1, 1, 2, cons_ty)])
    }

    fn check_array(&mut self, name: NameId) -> bool {
        let Some(d) = self.env.get(name) else { return false };
        if d.uparams.len() != 1 {
            return false;
        }
        let up = d.uparams[0];
        let u = self.lv.mk(LNode::Param(up));
        let succ_u = self.lv.mk(LNode::Succ(u));
        let sort_u = self.mk_sort(succ_u);
        let lvs = self.lv.mk_list(&[u]);
        let list_u = self.mk_const(self.pre.list, lvs);
        let array_u = self.mk_const(self.pre.array, lvs);
        let ty = self.mk_pi(sort_u, sort_u);
        let flags = Flags {
            is_rec: false,
            is_impredicative: false,
            is_k: false,
            has_projections: true,
            has_eta: true,
            has_large_elim: true,
        };
        let mk = self.pre.array_mk;
        if !self.basic_shape(name, 1, 1, 0, succ_u, flags, ty, &[(mk, 0, 1, 1)]) {
            return false;
        }
        if !self.need(self.pre.list) {
            return false;
        }
        let b0 = self.mk_bvar(0);
        let list_b0 = self.mk_app(list_u, b0);
        let b1 = self.mk_bvar(1);
        let array_b1 = self.mk_app(array_u, b1);
        let body = self.mk_pi(list_b0, array_b1);
        let ctor_ty = self.mk_pi(sort_u, body);
        self.induct_shape(name, 1, 1, 0, succ_u, flags, ty, &[(mk, 0, 1, 1, ctor_ty)])
    }

    fn check_uint8(&mut self, name: NameId) -> bool {
        let one = self.lv.mk(LNode::Succ(0));
        let sort1 = self.mk_sort(one);
        let eight = self.mk_nat(Nat::from_u64(8));
        let l0 = self.lv.mk_list(&[0]);
        let u8 = self.c0(self.pre.uint8);
        let flags = Flags {
            is_rec: false,
            is_impredicative: false,
            is_k: false,
            has_projections: true,
            has_eta: true,
            has_large_elim: true,
        };
        let of_bv = self.pre.uint8_of_bitvec;
        if !self.basic_shape(name, 0, 0, 0, one, flags, sort1, &[(of_bv, 0, 0, 1)]) {
            return false;
        }
        if !(self.need(self.pre.of_nat_of_nat)
            && self.need(self.pre.nat)
            && self.need(self.pre.inst_of_nat_nat)
            && self.need(self.pre.bit_vec))
        {
            return false;
        }
        let ofnat = self.mk_const(self.pre.of_nat_of_nat, l0);
        let nat = self.c0(self.pre.nat);
        let inst = self.c0(self.pre.inst_of_nat_nat);
        let inst8 = self.mk_app(inst, eight);
        let n8 = self.mk_apps(ofnat, &[nat, eight, inst8]);
        let bv_c = self.c0(self.pre.bit_vec);
        let bv = self.mk_app(bv_c, n8);
        let ctor_ty = self.mk_pi(bv, u8);
        self.induct_shape(name, 0, 0, 0, one, flags, sort1, &[(of_bv, 0, 0, 1, ctor_ty)])
    }

    fn check_fin(&mut self, name: NameId) -> bool {
        let one = self.lv.mk(LNode::Succ(0));
        let sort1 = self.mk_sort(one);
        let nat = self.c0(self.pre.nat);
        let fin = self.c0(self.pre.fin);
        let ty = self.mk_pi(nat, sort1);
        let flags = Flags {
            is_rec: false,
            is_impredicative: false,
            is_k: false,
            has_projections: true,
            has_eta: true,
            has_large_elim: true,
        };
        let fin_mk = self.pre.fin_mk;
        if !self.basic_shape(name, 0, 1, 0, one, flags, ty, &[(fin_mk, 0, 1, 2)]) {
            return false;
        }
        if !(self.need(self.pre.nat) && self.need(self.pre.lt) && self.need(self.pre.inst_lt_nat)) {
            return false;
        }
        let l0 = self.lv.mk_list(&[0]);
        let lt_c = self.mk_const(self.pre.lt, l0);
        let inst_lt = self.c0(self.pre.inst_lt_nat);
        let b0 = self.mk_bvar(0);
        let b1 = self.mk_bvar(1);
        let is_lt = self.mk_apps(lt_c, &[nat, inst_lt, b0, b1]);
        let b2 = self.mk_bvar(2);
        let fin_n = self.mk_app(fin, b2);
        let pi_is_lt = self.mk_pi(is_lt, fin_n);
        let pi_val = self.mk_pi(nat, pi_is_lt);
        let ctor_ty = self.mk_pi(nat, pi_val);
        self.induct_shape(name, 0, 1, 0, one, flags, ty, &[(fin_mk, 0, 1, 2, ctor_ty)])
    }

    fn check_bit_vec(&mut self, name: NameId) -> bool {
        let one = self.lv.mk(LNode::Succ(0));
        let sort1 = self.mk_sort(one);
        let nat = self.c0(self.pre.nat);
        let ty = self.mk_pi(nat, sort1);
        let flags = Flags {
            is_rec: false,
            is_impredicative: false,
            is_k: false,
            has_projections: true,
            has_eta: true,
            has_large_elim: true,
        };
        let of_fin = self.pre.bit_vec_of_fin;
        if !self.basic_shape(name, 0, 1, 0, one, flags, ty, &[(of_fin, 0, 1, 1)]) {
            return false;
        }
        if !(self.need(self.pre.nat)
            && self.need(self.pre.fin)
            && self.need(self.pre.of_nat_of_nat)
            && self.need(self.pre.inst_of_nat_nat)
            && self.need(self.pre.inst_pow_nat)
            && self.need(self.pre.inst_nat_pow_nat)
            && self.need(self.pre.inst_hpow)
            && self.need(self.pre.hpow))
        {
            return false;
        }
        let fin = self.c0(self.pre.fin);
        let bv = self.c0(self.pre.bit_vec);
        let two = self.mk_nat(Nat::from_u64(2));
        let l0 = self.lv.mk_list(&[0]);
        let l000 = self.lv.mk_list(&[0, 0, 0]);
        let l00 = self.lv.mk_list(&[0, 0]);
        let ofnat = self.mk_const(self.pre.of_nat_of_nat, l0);
        let inst = self.c0(self.pre.inst_of_nat_nat);
        let inst2 = self.mk_app(inst, two);
        let ofnat2 = self.mk_apps(ofnat, &[nat, two, inst2]);
        let inst_pow = self.mk_const(self.pre.inst_pow_nat, l0);
        let inst_nat_pow = self.c0(self.pre.inst_nat_pow_nat);
        let inst_pow_app = self.mk_apps(inst_pow, &[nat, inst_nat_pow]);
        let inst_hpow = self.mk_const(self.pre.inst_hpow, l00);
        let inst_hpow_app = self.mk_apps(inst_hpow, &[nat, nat, inst_pow_app]);
        let hpow = self.mk_const(self.pre.hpow, l000);
        let b0 = self.mk_bvar(0);
        let pow2w = self.mk_apps(hpow, &[nat, nat, nat, inst_hpow_app, ofnat2, b0]);
        let fin_pow = self.mk_app(fin, pow2w);
        let b1 = self.mk_bvar(1);
        let bv_w = self.mk_app(bv, b1);
        let pi_tofin = self.mk_pi(fin_pow, bv_w);
        let ctor_ty = self.mk_pi(nat, pi_tofin);
        self.induct_shape(name, 0, 1, 0, one, flags, ty, &[(of_fin, 0, 1, 1, ctor_ty)])
    }

    fn check_is_valid_utf8(&mut self, name: NameId) -> bool {
        let sort0 = self.mk_sort(0);
        let ba = self.c0(self.pre.byte_array);
        let ty = self.mk_pi(ba, sort0);
        let flags = Flags {
            is_rec: false,
            is_impredicative: true,
            is_k: false,
            has_projections: false,
            has_eta: false,
            has_large_elim: false,
        };
        let intro = self.pre.is_valid_utf8_intro;
        if !self.basic_shape(name, 0, 1, 0, 0, flags, ty, &[(intro, 0, 1, 2)]) {
            return false;
        }
        if !(self.need(self.pre.byte_array)
            && self.need(self.pre.list)
            && self.need(self.pre.char)
            && self.need(self.pre.eq)
            && self.need(self.pre.list_utf8_encode))
        {
            return false;
        }
        let valid = self.c0(self.pre.byte_array_is_valid_utf8);
        let l0 = self.lv.mk_list(&[0]);
        let list_c = self.mk_const(self.pre.list, l0);
        let char = self.c0(self.pre.char);
        let list_char = self.mk_app(list_c, char);
        let one = self.lv.mk(LNode::Succ(0));
        let l1 = self.lv.mk_list(&[one]);
        let eq_c = self.mk_const(self.pre.eq, l1);
        let utf8 = self.c0(self.pre.list_utf8_encode);
        let b0 = self.mk_bvar(0);
        let b1 = self.mk_bvar(1);
        let m_enc = self.mk_app(utf8, b0);
        let hm_ty = self.mk_apps(eq_c, &[ba, b1, m_enc]);
        let b2 = self.mk_bvar(2);
        let res = self.mk_app(valid, b2);
        let pi_hm = self.mk_pi(hm_ty, res);
        let pi_m = self.mk_pi(list_char, pi_hm);
        let ctor_ty = self.mk_pi(ba, pi_m);
        self.induct_shape(name, 0, 1, 0, 0, flags, ty, &[(intro, 0, 1, 2, ctor_ty)])
    }

    fn check_byte_array(&mut self, name: NameId) -> bool {
        let one = self.lv.mk(LNode::Succ(0));
        let sort1 = self.mk_sort(one);
        let flags = Flags {
            is_rec: false,
            is_impredicative: false,
            is_k: false,
            has_projections: true,
            has_eta: true,
            has_large_elim: true,
        };
        let mk = self.pre.byte_array_mk;
        if !self.basic_shape(name, 0, 0, 0, one, flags, sort1, &[(mk, 0, 0, 1)]) {
            return false;
        }
        if !(self.need(self.pre.array) && self.need(self.pre.uint8)) {
            return false;
        }
        let l0 = self.lv.mk_list(&[0]);
        let arr0 = self.mk_const(self.pre.array, l0);
        let u8 = self.c0(self.pre.uint8);
        let arr_u8 = self.mk_app(arr0, u8);
        let ba = self.c0(self.pre.byte_array);
        let ctor_ty = self.mk_pi(arr_u8, ba);
        self.induct_shape(name, 0, 0, 0, one, flags, sort1, &[(mk, 0, 0, 1, ctor_ty)])
    }

    fn check_string(&mut self, name: NameId) -> bool {
        let one = self.lv.mk(LNode::Succ(0));
        let sort1 = self.mk_sort(one);
        let flags = Flags {
            is_rec: false,
            is_impredicative: false,
            is_k: false,
            has_projections: true,
            has_eta: true,
            has_large_elim: true,
        };
        let mk = self.pre.string_mk;
        if !self.basic_shape(name, 0, 0, 0, one, flags, sort1, &[(mk, 0, 0, 2)]) {
            return false;
        }
        if !(self.need(self.pre.byte_array) && self.need(self.pre.byte_array_is_valid_utf8)) {
            return false;
        }
        let ba = self.c0(self.pre.byte_array);
        let valid_c = self.c0(self.pre.byte_array_is_valid_utf8);
        let b0 = self.mk_bvar(0);
        let valid = self.mk_app(valid_c, b0);
        let s = self.c0(self.pre.string);
        let inner = self.mk_pi(valid, s);
        let ctor_ty = self.mk_pi(ba, inner);
        self.induct_shape(name, 0, 0, 0, one, flags, sort1, &[(mk, 0, 0, 2, ctor_ty)])
    }

    // ---- operations verified by their defining equations ----

    /// `Nat.add x 0 = x`, `Nat.add x (succ y) = succ (Nat.add x y)`: by induction on the second argument these
    /// fix `Nat.add` on all numerals as addition.
    fn check_add(&mut self, name: NameId) -> bool {
        if !self.pre.nat_ok {
            return false;
        }
        let ty = self.nat_bin_nat_ty();
        self.check_equations(name, ty, |k| {
            let nat = k.nat_ty();
            let x = k.open(nat);
            let y = k.open(nat);
            let zero = k.c0(k.pre.nat_zero);
            let succ = k.c0(k.pre.nat_succ);
            let add = k.c0(name);
            let lhs = k.app2(add, x, zero);
            if !k.def_eq(lhs, x)? {
                return Ok(false);
            }
            let sy = k.mk_app(succ, y);
            let lhs = k.app2(add, x, sy);
            let rec = k.app2(add, x, y);
            let rhs = k.mk_app(succ, rec);
            k.def_eq(lhs, rhs)
        })
    }

    /// `Nat.mul x 0 = 0`, `Nat.mul x (succ y) = Nat.add (Nat.mul x y) x`: by induction on the second argument,
    /// with `Nat.add` already verified, these fix `Nat.mul` as multiplication.
    fn check_mul(&mut self, name: NameId) -> bool {
        if !self.pre.nat_ok || !self.has_op(self.pre.nat_add, Op::Add) {
            return false;
        }
        let ty = self.nat_bin_nat_ty();
        self.check_equations(name, ty, |k| {
            let nat = k.nat_ty();
            let x = k.open(nat);
            let y = k.open(nat);
            let zero = k.c0(k.pre.nat_zero);
            let succ = k.c0(k.pre.nat_succ);
            let mul = k.c0(name);
            let add = k.c0(k.pre.nat_add);
            let lhs = k.app2(mul, x, zero);
            if !k.def_eq(lhs, zero)? {
                return Ok(false);
            }
            let sy = k.mk_app(succ, y);
            let lhs = k.app2(mul, x, sy);
            let rec = k.app2(mul, x, y);
            let rhs = k.app2(add, rec, x);
            k.def_eq(lhs, rhs)
        })
    }

    /// `Nat.pow m 0 = 1`, `Nat.pow m (succ n) = Nat.mul (Nat.pow m n) m`: by induction on the exponent, with
    /// `Nat.mul` verified, these fix `Nat.pow m n` as `m^n`.
    fn check_pow(&mut self, name: NameId) -> bool {
        if !self.pre.nat_ok || !self.has_op(self.pre.nat_mul, Op::Mul) {
            return false;
        }
        let ty = self.nat_bin_nat_ty();
        self.check_equations(name, ty, |k| {
            let nat = k.nat_ty();
            let m = k.open(nat);
            let n = k.open(nat);
            let zero = k.c0(k.pre.nat_zero);
            let succ = k.c0(k.pre.nat_succ);
            let pow = k.c0(name);
            let mul = k.c0(k.pre.nat_mul);
            let one = k.mk_nat(Nat::from_u64(1));
            let lhs = k.app2(pow, m, zero);
            if !k.def_eq(lhs, one)? {
                return Ok(false);
            }
            let sn = k.mk_app(succ, n);
            let lhs = k.app2(pow, m, sn);
            let rec = k.app2(pow, m, n);
            let rhs = k.app2(mul, rec, m);
            k.def_eq(lhs, rhs)
        })
    }

    /// `Nat.beq 0 0 = true`, `Nat.beq 0 (succ y) = false`, `Nat.beq (succ x) 0 = false`,
    /// `Nat.beq (succ x) (succ y) = Nat.beq x y`: by induction on the two arguments these fix `Nat.beq` as equality.
    fn check_beq(&mut self, name: NameId) -> bool {
        if !self.pre.nat_ok || !self.pre.bool_ok {
            return false;
        }
        let ty = self.nat_bin_bool_ty();
        self.check_equations(name, ty, |k| {
            let nat = k.nat_ty();
            let x = k.open(nat);
            let y = k.open(nat);
            let zero = k.c0(k.pre.nat_zero);
            let succ = k.c0(k.pre.nat_succ);
            let beq = k.c0(name);
            let btrue = k.c0(k.pre.bool_true);
            let bfalse = k.c0(k.pre.bool_false);
            let sx = k.mk_app(succ, x);
            let sy = k.mk_app(succ, y);
            let lhs = k.app2(beq, zero, zero);
            if !k.def_eq(lhs, btrue)? {
                return Ok(false);
            }
            let lhs = k.app2(beq, zero, sy);
            if !k.def_eq(lhs, bfalse)? {
                return Ok(false);
            }
            let lhs = k.app2(beq, sx, zero);
            if !k.def_eq(lhs, bfalse)? {
                return Ok(false);
            }
            let lhs = k.app2(beq, sx, sy);
            let rhs = k.app2(beq, x, y);
            k.def_eq(lhs, rhs)
        })
    }

    /// `Nat.ble 0 y = true`, `Nat.ble (succ x) 0 = false`, `Nat.ble (succ x) (succ y) = Nat.ble x y`: by
    /// induction on the two arguments these fix `Nat.ble` as `x <= y`.
    fn check_ble(&mut self, name: NameId) -> bool {
        if !self.pre.nat_ok || !self.pre.bool_ok {
            return false;
        }
        let ty = self.nat_bin_bool_ty();
        self.check_equations(name, ty, |k| {
            let nat = k.nat_ty();
            let x = k.open(nat);
            let y = k.open(nat);
            let zero = k.c0(k.pre.nat_zero);
            let succ = k.c0(k.pre.nat_succ);
            let ble = k.c0(name);
            let btrue = k.c0(k.pre.bool_true);
            let bfalse = k.c0(k.pre.bool_false);
            let sx = k.mk_app(succ, x);
            let sy = k.mk_app(succ, y);
            let lhs = k.app2(ble, zero, y);
            if !k.def_eq(lhs, btrue)? {
                return Ok(false);
            }
            let lhs = k.app2(ble, sx, zero);
            if !k.def_eq(lhs, bfalse)? {
                return Ok(false);
            }
            let lhs = k.app2(ble, sx, sy);
            let rhs = k.app2(ble, x, y);
            k.def_eq(lhs, rhs)
        })
    }

    /// `Nat.pred 0 = 0`, `Nat.pred (succ x) = x`: fixes `Nat.pred` as the predecessor.
    fn check_pred(&mut self) -> bool {
        if !self.pre.nat_ok {
            return false;
        }
        let nat = self.nat_ty();
        let ty = self.mk_pi(nat, nat);
        let name = self.pre.nat_pred;
        self.check_equations(name, ty, |k| {
            let nat = k.nat_ty();
            let x = k.open(nat);
            let zero = k.c0(k.pre.nat_zero);
            let succ = k.c0(k.pre.nat_succ);
            let pred = k.c0(name);
            let lhs = k.mk_app(pred, zero);
            if !k.def_eq(lhs, zero)? {
                return Ok(false);
            }
            let sx = k.mk_app(succ, x);
            let lhs = k.mk_app(pred, sx);
            k.def_eq(lhs, x)
        })
    }

    /// `Nat.sub x 0 = x`, `Nat.sub x (succ y) = Nat.pred (Nat.sub x y)`: by induction on the second argument,
    /// with `Nat.pred` verified, these fix `Nat.sub` as truncated subtraction.
    fn check_sub(&mut self, name: NameId) -> bool {
        if !self.pre.nat_ok || !self.check_pred() {
            return false;
        }
        let ty = self.nat_bin_nat_ty();
        self.check_equations(name, ty, |k| {
            let nat = k.nat_ty();
            let x = k.open(nat);
            let y = k.open(nat);
            let zero = k.c0(k.pre.nat_zero);
            let succ = k.c0(k.pre.nat_succ);
            let sub = k.c0(name);
            let pred = k.c0(k.pre.nat_pred);
            let lhs = k.app2(sub, x, zero);
            if !k.def_eq(lhs, x)? {
                return Ok(false);
            }
            let sy = k.mk_app(succ, y);
            let lhs = k.app2(sub, x, sy);
            let rec = k.app2(sub, x, y);
            let rhs = k.mk_app(pred, rec);
            k.def_eq(lhs, rhs)
        })
    }

    /// `Nat.shiftLeft a 0 = a`, `Nat.shiftLeft a (succ m) = Nat.shiftLeft (Nat.mul 2 a) m`: by induction on the
    /// shift amount, with `Nat.mul` verified, `Nat.shiftLeft a m = a * 2^m`, which is the kernel's native shift.
    fn check_shift_left(&mut self, name: NameId) -> bool {
        if !self.pre.nat_ok || !self.has_op(self.pre.nat_mul, Op::Mul) {
            return false;
        }
        let ty = self.nat_bin_nat_ty();
        self.check_equations(name, ty, |k| {
            let nat = k.nat_ty();
            let a = k.open(nat);
            let m = k.open(nat);
            let zero = k.c0(k.pre.nat_zero);
            let succ = k.c0(k.pre.nat_succ);
            let shl = k.c0(name);
            let mul = k.c0(k.pre.nat_mul);
            let two = k.mk_nat(Nat::from_u64(2));
            let lhs = k.app2(shl, a, zero);
            if !k.def_eq(lhs, a)? {
                return Ok(false);
            }
            let sm = k.mk_app(succ, m);
            let lhs = k.app2(shl, a, sm);
            let doubled = k.app2(mul, two, a);
            let rhs = k.app2(shl, doubled, m);
            k.def_eq(lhs, rhs)
        })
    }

    /// `Nat.shiftRight a 0 = a`, `Nat.shiftRight a (succ m) = Nat.div (Nat.shiftRight a m) 2`: by induction on the
    /// shift amount, with `Nat.div` verified, `Nat.shiftRight a m = a / 2^m`, which is the kernel's native shift.
    fn check_shift_right(&mut self, name: NameId) -> bool {
        if !self.pre.nat_ok || !self.has_op(self.pre.nat_div, Op::Div) {
            return false;
        }
        let ty = self.nat_bin_nat_ty();
        self.check_equations(name, ty, |k| {
            let nat = k.nat_ty();
            let a = k.open(nat);
            let m = k.open(nat);
            let zero = k.c0(k.pre.nat_zero);
            let succ = k.c0(k.pre.nat_succ);
            let shr = k.c0(name);
            let div = k.c0(k.pre.nat_div);
            let two = k.mk_nat(Nat::from_u64(2));
            let lhs = k.app2(shr, a, zero);
            if !k.def_eq(lhs, a)? {
                return Ok(false);
            }
            let sm = k.mk_app(succ, m);
            let lhs = k.app2(shr, a, sm);
            let rec = k.app2(shr, a, m);
            let rhs = k.app2(div, rec, two);
            k.def_eq(lhs, rhs)
        })
    }

    /// `ByteArray.size` is the length of the byte list. The equations verify the whole chain from `ByteArray.size`
    /// through `Array.size`, `Array.toList`, `List.length` and `ByteArray.data`; `List.length` is fixed by its two
    /// equations (with `Nat.add` verified), and `Array.toList`/`ByteArray.data` are the projections of the structures.
    fn check_bytes_size(&mut self, name: NameId) -> bool {
        if !self.pre.nat_ok || !self.pre.bytearray_ok || !self.has_op(self.pre.nat_add, Op::Add) {
            return false;
        }
        let ba = self.c0(self.pre.byte_array);
        let nat = self.nat_ty();
        let ty = self.mk_pi(ba, nat);
        self.check_equations(name, ty, |k| {
            let l0 = k.lv.mk_list(&[0]);
            let u8 = k.c0(k.pre.uint8);
            let list_c = k.mk_const(k.pre.list, l0);
            let list_u8 = k.mk_app(list_c, u8);
            let nil_c = k.mk_const(k.pre.list_nil, l0);
            let nil = k.mk_app(nil_c, u8);
            let cons = k.mk_const(k.pre.list_cons, l0);
            let len = k.mk_const(k.pre.list_length, l0);
            let add = k.c0(k.pre.nat_add);
            let zero = k.c0(k.pre.nat_zero);
            let one = k.mk_nat(Nat::from_u64(1));
            // List.length UInt8 [] = 0
            let lhs = k.app2(len, u8, nil);
            if !k.def_eq(lhs, zero)? {
                return Ok(false);
            }
            // List.length UInt8 (cons h t) = Nat.add (List.length UInt8 t) 1
            let h = k.open(u8);
            let t = k.open(list_u8);
            let cons_ht = k.mk_apps(cons, &[u8, h, t]);
            let lhs = k.app2(len, u8, cons_ht);
            let rec = k.app2(len, u8, t);
            let rhs = k.app2(add, rec, one);
            if !k.def_eq(lhs, rhs)? {
                return Ok(false);
            }
            // Array.toList UInt8 (Array.mk UInt8 l) = l
            let l = k.open(list_u8);
            let arr_mk = k.mk_const(k.pre.array_mk, l0);
            let to_list = k.mk_const(k.pre.array_to_list, l0);
            let arr = k.mk_apps(arr_mk, &[u8, l]);
            let lhs = k.app2(to_list, u8, arr);
            if !k.def_eq(lhs, l)? {
                return Ok(false);
            }
            // Array.size UInt8 a = List.length UInt8 (Array.toList UInt8 a)
            let arr_c = k.mk_const(k.pre.array, l0);
            let arr_ty = k.mk_app(arr_c, u8);
            let a = k.open(arr_ty);
            let size = k.mk_const(k.pre.array_size, l0);
            let lhs = k.app2(size, u8, a);
            let tl = k.app2(to_list, u8, a);
            let rhs = k.app2(len, u8, tl);
            if !k.def_eq(lhs, rhs)? {
                return Ok(false);
            }
            // ByteArray.data a = Proj ByteArray 0 a
            let ba_ty = k.c0(k.pre.byte_array);
            let a = k.open(ba_ty);
            let data = k.c0(k.pre.byte_array_data);
            let proj = k.mk_proj(k.pre.byte_array, 0, a);
            let lhs = k.mk_app(data, a);
            if !k.def_eq(lhs, proj)? {
                return Ok(false);
            }
            // ByteArray.size a = Array.size UInt8 (ByteArray.data a)
            let a = k.open(ba_ty);
            let f = k.c0(name);
            let lhs = k.mk_app(f, a);
            let da = k.mk_app(data, a);
            let rhs = k.app2(size, u8, da);
            k.def_eq(lhs, rhs)
        })
    }

    /// `ByteArray.getAsNat!` is the byte at an index (0 out of range). The equations fix `getAsNat!.go` on all lists
    /// and indices, tie `getAsNat!` to `go` on `Array.toList (ByteArray.data a)`, and fix the byte representation
    /// `UInt8.ofNat k = UInt8.ofBitVec (BitVec.ofNat 8 k)` with `BitVec.toNat 8 (BitVec.ofNat 8 k) = k % 256`; with
    /// `Nat.mod` and `Nat.pow` verified, this is `k` for every byte `0 <= k < 256`.
    fn check_bytes_get(&mut self, name: NameId) -> bool {
        if !self.pre.nat_ok
            || !self.pre.bytearray_ok
            || !self.has_op(self.pre.nat_add, Op::Add)
            || !self.has_op(self.pre.nat_mod, Op::Mod)
            || !self.has_op(self.pre.nat_pow, Op::Pow)
        {
            return false;
        }
        let ba = self.c0(self.pre.byte_array);
        let nat = self.nat_ty();
        let inner = self.mk_pi(nat, nat);
        let ty = self.mk_pi(ba, inner);
        self.check_equations(name, ty, |k| {
            let l0 = k.lv.mk_list(&[0]);
            let u8 = k.c0(k.pre.uint8);
            let list_c = k.mk_const(k.pre.list, l0);
            let list_u8 = k.mk_app(list_c, u8);
            let nil_c = k.mk_const(k.pre.list_nil, l0);
            let nil = k.mk_app(nil_c, u8);
            let cons = k.mk_const(k.pre.list_cons, l0);
            let to_list = k.mk_const(k.pre.array_to_list, l0);
            let arr_mk = k.mk_const(k.pre.array_mk, l0);
            let data = k.c0(k.pre.byte_array_data);
            let go = k.c0(k.pre.byte_array_get_go);
            let zero = k.c0(k.pre.nat_zero);
            let succ = k.c0(k.pre.nat_succ);
            let eight = k.mk_nat(Nat::from_u64(8));
            let n256 = k.mk_nat(Nat::from_u64(256));

            // Array.toList UInt8 (Array.mk UInt8 l) = l and ByteArray.data a = Proj ByteArray 0 a.
            let l = k.open(list_u8);
            let arr = k.mk_apps(arr_mk, &[u8, l]);
            let lhs = k.app2(to_list, u8, arr);
            if !k.def_eq(lhs, l)? {
                return Ok(false);
            }
            let a = k.open(ba);
            let proj = k.mk_proj(k.pre.byte_array, 0, a);
            let lhs = k.mk_app(data, a);
            if !k.def_eq(lhs, proj)? {
                return Ok(false);
            }

            // ByteArray.getAsNat! a i = go (Array.toList UInt8 (ByteArray.data a)) i
            let i = k.open(nat);
            let f = k.c0(name);
            let lhs = k.app2(f, a, i);
            let da = k.mk_app(data, a);
            let list = k.app2(to_list, u8, da);
            let rhs = k.app2(go, list, i);
            if !k.def_eq(lhs, rhs)? {
                return Ok(false);
            }

            // go [] i = 0
            let i = k.open(nat);
            let lhs = k.app2(go, nil, i);
            if !k.def_eq(lhs, zero)? {
                return Ok(false);
            }

            // go (cons b t) 0 = BitVec.toNat 8 (UInt8.toBitVec b)
            let b = k.open(u8);
            let t = k.open(list_u8);
            let cons_bt = k.mk_apps(cons, &[u8, b, t]);
            let lhs = k.app2(go, cons_bt, zero);
            let to_nat = k.c0(k.pre.bit_vec_to_nat);
            let to_bv = k.c0(k.pre.uint8_to_bit_vec);
            let tbv = k.mk_app(to_bv, b);
            let rhs = k.app2(to_nat, eight, tbv);
            if !k.def_eq(lhs, rhs)? {
                return Ok(false);
            }

            // go (cons b t) (succ i) = go t i
            let b = k.open(u8);
            let t = k.open(list_u8);
            let i = k.open(nat);
            let cons_bt = k.mk_apps(cons, &[u8, b, t]);
            let si = k.mk_app(succ, i);
            let lhs = k.app2(go, cons_bt, si);
            let rhs = k.app2(go, t, i);
            if !k.def_eq(lhs, rhs)? {
                return Ok(false);
            }

            // UInt8.ofNat n = UInt8.ofBitVec (BitVec.ofNat 8 n)
            let n = k.open(nat);
            let of_nat = k.c0(k.pre.uint8_of_nat);
            let of_bv = k.c0(k.pre.uint8_of_bitvec);
            let bv_of_nat = k.c0(k.pre.bit_vec_of_nat);
            let lhs = k.mk_app(of_nat, n);
            let bvn = k.app2(bv_of_nat, eight, n);
            let rhs = k.mk_app(of_bv, bvn);
            if !k.def_eq(lhs, rhs)? {
                return Ok(false);
            }

            // UInt8.toBitVec b = Proj UInt8 0 b
            let b = k.open(u8);
            let f = k.c0(k.pre.uint8_to_bit_vec);
            let lhs = k.mk_app(f, b);
            let rhs = k.mk_proj(k.pre.uint8, 0, b);
            if !k.def_eq(lhs, rhs)? {
                return Ok(false);
            }

            // BitVec.toNat 8 x = Proj Fin 0 (Proj BitVec 0 x)
            let bvc = k.c0(k.pre.bit_vec);
            let bv8 = k.mk_app(bvc, eight);
            let x = k.open(bv8);
            let f = k.c0(k.pre.bit_vec_to_nat);
            let lhs = k.app2(f, eight, x);
            let inner = k.mk_proj(k.pre.bit_vec, 0, x);
            let rhs = k.mk_proj(k.pre.fin, 0, inner);
            if !k.def_eq(lhs, rhs)? {
                return Ok(false);
            }

            // BitVec.toFin 8 x = Proj BitVec 0 x
            let x = k.open(bv8);
            let f = k.c0(k.pre.bit_vec_to_fin);
            let lhs = k.app2(f, eight, x);
            let rhs = k.mk_proj(k.pre.bit_vec, 0, x);
            if !k.def_eq(lhs, rhs)? {
                return Ok(false);
            }

            // Fin.val 256 f = Proj Fin 0 f
            let finc = k.c0(k.pre.fin);
            let fin256 = k.mk_app(finc, n256);
            let f = k.open(fin256);
            let fv = k.c0(k.pre.fin_val);
            let lhs = k.app2(fv, n256, f);
            let rhs = k.mk_proj(k.pre.fin, 0, f);
            if !k.def_eq(lhs, rhs)? {
                return Ok(false);
            }

            // BitVec.ofNat 8 n = BitVec.ofFin 8 (Fin.Internal.ofNat 256 proof n)
            let n = k.open(nat);
            let pc = k.c0(k.pre.bit_vec_of_nat_proof);
            let proof = k.mk_app(pc, eight);
            let bon = k.c0(k.pre.bit_vec_of_nat);
            let lhs = k.app2(bon, eight, n);
            let bof = k.c0(k.pre.bit_vec_of_fin);
            let fion = k.c0(k.pre.fin_internal_of_nat);
            let fion_app = k.mk_apps(fion, &[n256, proof, n]);
            let rhs = k.app2(bof, eight, fion_app);
            if !k.def_eq(lhs, rhs)? {
                return Ok(false);
            }

            // Fin.Internal.ofNat 256 proof n = Fin.mk 256 (Nat.mod n 256) (Nat.mod_lt n 256 proof)
            let n = k.open(nat);
            let pc = k.c0(k.pre.bit_vec_of_nat_proof);
            let proof = k.mk_app(pc, eight);
            let fion = k.c0(k.pre.fin_internal_of_nat);
            let lhs = k.mk_apps(fion, &[n256, proof, n]);
            let mod_ = k.c0(k.pre.nat_mod);
            let val = k.app2(mod_, n, n256);
            let ml = k.c0(k.pre.nat_mod_lt);
            let lt = k.mk_apps(ml, &[n, n256, proof]);
            let fm = k.c0(k.pre.fin_mk);
            let rhs = k.mk_apps(fm, &[n256, val, lt]);
            if !k.def_eq(lhs, rhs)? {
                return Ok(false);
            }

            // The power and order used by the types must be the genuine Nat.pow and Nat.lt:
            // HPow.hPow Nat Nat Nat (instHPow Nat Nat (instPowNat Nat instNatPowNat)) 2 w = Nat.pow 2 w
            // and LT.lt Nat instLTNat a b = Nat.lt a b.
            let nat = k.nat_ty();
            let l0 = k.lv.mk_list(&[0]);
            let l000 = k.lv.mk_list(&[0, 0, 0]);
            let l00 = k.lv.mk_list(&[0, 0]);
            let two = k.mk_nat(Nat::from_u64(2));
            let ofnat = k.mk_const(k.pre.of_nat_of_nat, l0);
            let inst = k.c0(k.pre.inst_of_nat_nat);
            let inst2 = k.mk_app(inst, two);
            let ofnat2 = k.mk_apps(ofnat, &[nat, two, inst2]);
            let inst_pow = k.mk_const(k.pre.inst_pow_nat, l0);
            let inst_nat_pow = k.c0(k.pre.inst_nat_pow_nat);
            let inst_pow_app = k.mk_apps(inst_pow, &[nat, inst_nat_pow]);
            let inst_hpow = k.mk_const(k.pre.inst_hpow, l00);
            let inst_hpow_app = k.mk_apps(inst_hpow, &[nat, nat, inst_pow_app]);
            let hpow = k.mk_const(k.pre.hpow, l000);
            let w = k.open(nat);
            let lhs = k.mk_apps(hpow, &[nat, nat, nat, inst_hpow_app, ofnat2, w]);
            let nat_pow = k.c0(k.pre.nat_pow);
            let rhs = k.app2(nat_pow, ofnat2, w);
            let ok = k.def_eq(lhs, rhs)?;
            k.close(1);
            if !ok {
                return Ok(false);
            }
            let lt_c = k.mk_const(k.pre.lt, l0);
            let inst_lt = k.c0(k.pre.inst_lt_nat);
            let a = k.open(nat);
            let b = k.open(nat);
            let lhs = k.mk_apps(lt_c, &[nat, inst_lt, a, b]);
            let nat_lt = k.c0(k.pre.nat_lt);
            let rhs = k.app2(nat_lt, a, b);
            let ok = k.def_eq(lhs, rhs)?;
            k.close(2);
            Ok(ok)
        })
    }

    // ---- operations verified against Lean's terms ----

    /// Build the expressions of one data block. `uparams` gives the declaration's level parameters in order.
    /// Returns the expression table, the `R` root (value, or type for an inductive) and the `T` root (type of a def).
    fn build_terms(&mut self, body: &[&str], uparams: &[NameId]) -> Option<(Vec<ExprId>, ExprId, Option<ExprId>)> {
        let mut levels: Vec<LevelId> = vec![0];
        let mut exprs: Vec<ExprId> = Vec::new();
        let mut i = 0usize;
        let lline = *body.get(i)?;
        i += 1;
        let lt: Vec<&str> = lline.split_whitespace().collect();
        if lt.first() != Some(&"L") {
            return None;
        }
        let nl: usize = lt.get(1)?.parse().ok()?;
        for _ in 0..nl {
            let line = *body.get(i)?;
            i += 1;
            let t: Vec<&str> = line.split_whitespace().collect();
            let l = match *t.first()? {
                "p" => {
                    let idx: usize = t.get(1)?.parse().ok()?;
                    let n = *uparams.get(idx)?;
                    self.lv.mk(LNode::Param(n))
                }
                "s" => {
                    let a: usize = t.get(1)?.parse().ok()?;
                    let a = *levels.get(a)?;
                    self.lv.mk(LNode::Succ(a))
                }
                "m" => {
                    let a: usize = t.get(1)?.parse().ok()?;
                    let b: usize = t.get(2)?.parse().ok()?;
                    self.lv.mk(LNode::Max(*levels.get(a)?, *levels.get(b)?))
                }
                "i" => {
                    let a: usize = t.get(1)?.parse().ok()?;
                    let b: usize = t.get(2)?.parse().ok()?;
                    self.lv.mk(LNode::IMax(*levels.get(a)?, *levels.get(b)?))
                }
                _ => return None,
            };
            levels.push(l);
        }
        let eline = *body.get(i)?;
        i += 1;
        let et: Vec<&str> = eline.split_whitespace().collect();
        if et.first() != Some(&"E") {
            return None;
        }
        let ne: usize = et.get(1)?.parse().ok()?;
        for _ in 0..ne {
            let line = *body.get(i)?;
            i += 1;
            let t: Vec<&str> = line.split_whitespace().collect();
            let e = match *t.first()? {
                "b" => {
                    let k: u32 = t.get(1)?.parse().ok()?;
                    self.mk_bvar(k)
                }
                "s" => {
                    let l: usize = t.get(1)?.parse().ok()?;
                    self.mk_sort(*levels.get(l)?)
                }
                "c" => {
                    let name = self.dotted_lean(t.get(1)?);
                    let n: usize = t.get(2)?.parse().ok()?;
                    let mut ls = Vec::with_capacity(n);
                    for j in 0..n {
                        let li: usize = t.get(3 + j)?.parse().ok()?;
                        ls.push(*levels.get(li)?);
                    }
                    let lvs = self.lv.mk_list(&ls);
                    self.mk_const(name, lvs)
                }
                "a" => {
                    let f: usize = t.get(1)?.parse().ok()?;
                    let a: usize = t.get(2)?.parse().ok()?;
                    self.mk_app(*exprs.get(f)?, *exprs.get(a)?)
                }
                "l" => {
                    let ty: usize = t.get(1)?.parse().ok()?;
                    let b: usize = t.get(2)?.parse().ok()?;
                    self.mk_lam(*exprs.get(ty)?, *exprs.get(b)?)
                }
                "p" => {
                    let ty: usize = t.get(1)?.parse().ok()?;
                    let b: usize = t.get(2)?.parse().ok()?;
                    self.mk_pi(*exprs.get(ty)?, *exprs.get(b)?)
                }
                "t" => {
                    let ty: usize = t.get(1)?.parse().ok()?;
                    let v: usize = t.get(2)?.parse().ok()?;
                    let b: usize = t.get(3)?.parse().ok()?;
                    self.mk_let(*exprs.get(ty)?, *exprs.get(v)?, *exprs.get(b)?)
                }
                "j" => {
                    let s = self.dotted_lean(t.get(1)?);
                    let idx: u32 = t.get(2)?.parse().ok()?;
                    let x: usize = t.get(3)?.parse().ok()?;
                    self.mk_proj(s, idx, *exprs.get(x)?)
                }
                "n" => {
                    let n = Nat::from_decimal(t.get(1)?)?;
                    self.mk_nat(n)
                }
                _ => return None,
            };
            exprs.push(e);
        }
        let mut rroot: Option<ExprId> = None;
        let mut troot: Option<ExprId> = None;
        while i < body.len() {
            let line = body[i];
            i += 1;
            let t: Vec<&str> = line.split_whitespace().collect();
            match t.first().copied() {
                Some("R") => {
                    let ri: usize = t.get(1)?.parse().ok()?;
                    rroot = Some(*exprs.get(ri)?);
                }
                Some("T") => {
                    let ti: usize = t.get(1)?.parse().ok()?;
                    troot = Some(*exprs.get(ti)?);
                }
                _ => return None,
            }
        }
        Some((exprs, rroot?, troot))
    }

    /// Verify the op `op` against Lean's terms (computing it natively is right only when every constant the result
    /// depends on, transitively, is the one we know): its definition and every constant its terms mention have one of
    /// Lean's shapes. The dependency ops must already be verified. `need_bool` requires `bool_ok` (the closure uses
    /// `dite`/`ite`).
    fn check_data_op(&mut self, op: &str, deps: &[(NameId, Op)], need_bool: bool) -> bool {
        if !self.pre.nat_ok || (need_bool && !self.pre.bool_ok) {
            return false;
        }
        for &(n, o) in deps {
            if !self.has_op(n, o) {
                return false;
            }
        }
        self.known_shape(op)
    }

    /// `known_shape` for a type that has literals. What a literal is worth is decided by every constant below its type,
    /// so each of them is compared. When a constant has no known shape the file may be of a Lean version we have no
    /// terms of: a literal then ends in exit 2. (Where the shape of a type itself is wrong, `check_string` and the
    /// like, a literal is refused, exit 1.)
    fn known_root(&mut self, s: &str) -> bool {
        let ok = self.known_shape(s);
        if !ok {
            self.pre.unjudged = true
        }
        ok
    }

    /// The constant `s` equals one of its shapes in ops_data.txt, type and value, and so does all they mention. Shapes
    /// of different Lean versions may meet in one file: each computes the same function from the same parts, and the
    /// declaration was type checked, so the parts fit. What has no shape is refused, unless its type is a proposition
    /// (a theorem; an axiom in a file that leaves proofs out): any two proofs of one proposition are equal (rule 4 of
    /// `def_eq`), so which one it is cannot change the value of the operation.
    fn known_shape(&mut self, s: &str) -> bool {
        // read once, by the first that asks; out of `self` while the kernel is at work with it
        let shapes = std::mem::take(&mut self.pre.shapes);
        let shapes = if shapes.is_empty() { parse_blocks(OPS_DATA) } else { shapes };
        let ok = self.known_in(s, &shapes);
        self.pre.shapes = shapes;
        ok
    }

    fn known_in(&mut self, s: &str, blocks: &Shapes) -> bool {
        let name = self.dotted_lean(s);
        if let Some(&k) = self.pre.known.get(&name) {
            return k;
        }
        let Some(shapes) = blocks.get(s) else {
            // a constructor or a recursor stands for its inductive type
            let Some(d) = self.env.get(name) else { return self.no_shape(s) };
            let of = match &d.kind {
                Kind::Ctor(c) => c.induct,
                Kind::Rec(r) => r.major,
                _ => {
                    let t = d.ty;
                    return matches!(self.is_prop(t), Ok(true)) || self.no_shape(s);
                }
            };
            let Some((ind, _)) = s.rsplit_once('.') else { return self.no_shape(s) };
            return if self.dotted_lean(ind) == of && blocks.contains_key(ind) {
                self.known_in(ind, blocks)
            } else {
                self.no_shape(s)
            };
        };
        let Some(blk) = shapes.iter().find(|b| if b.is_ind { self.ind_is(name, b) } else { self.def_is(name, b) })
        else {
            self.pre.known.insert(name, false);
            return self.no_shape(s);
        };
        // an inductive type meets itself in its constructors; nothing else can meet it before this call is over
        self.pre.known.insert(name, true);
        let (nl, mut ok) = (blk.body.iter().position(|l| l.starts_with("E ")).unwrap_or(blk.body.len()), true);
        for l in &blk.body[nl..] {
            if let Some(c) = l.strip_prefix("c ").or_else(|| l.strip_prefix("j ")) {
                ok = ok && self.known_in(c.split(' ').next().unwrap_or(""), blocks);
            }
        }
        self.pre.known.insert(name, ok);
        ok
    }

    fn no_shape(&mut self, s: &str) -> bool {
        if debug_prelude() {
            eprintln!("prelude: {s} has none of Lean's shapes");
        }
        false
    }

    fn def_is(&mut self, name: NameId, blk: &DataBlock) -> bool {
        let (uparams, dty, value) = match self.env.get(name) {
            Some(d) => match &d.kind {
                Kind::Def { value, .. } => (d.uparams.clone(), d.ty, *value),
                _ => return false,
            },
            _ => return false,
        };
        if blk.header.get(1).and_then(|s| s.parse().ok()) != Some(uparams.len()) {
            return false;
        }
        match self.build_terms(&blk.body, &uparams) {
            Some((_, root, Some(t))) => self.same_prelude_term(value, root) && self.same_prelude_term(dty, t),
            _ => false,
        }
    }

    fn ind_is(&mut self, name: NameId, blk: &DataBlock) -> bool {
        let h = &blk.header;
        if h.len() < 12 {
            return false;
        }
        let parse_u32 = |s: &str| s.parse::<u32>().ok();
        let nup = match parse_u32(h[1]) {
            Some(x) => x as usize,
            None => return false,
        };
        let num_params = match parse_u32(h[2]) {
            Some(x) => x,
            None => return false,
        };
        let num_indices = match parse_u32(h[3]) {
            Some(x) => x,
            None => return false,
        };
        let num_nested = match parse_u32(h[4]) {
            Some(x) => x,
            None => return false,
        };
        let flags = Flags {
            is_rec: h[5] == "1",
            is_impredicative: h[6] == "1",
            is_k: h[7] == "1",
            has_projections: h[8] == "1",
            has_eta: h[9] == "1",
            has_large_elim: h[10] == "1",
        };
        let nctors: usize = match parse_u32(h[11]) {
            Some(x) => x as usize,
            None => return false,
        };
        let (uparams, dty) = match self.env.get(name) {
            Some(d) if d.uparams.len() == nup => (d.uparams.clone(), d.ty),
            _ => return false,
        };
        let Some((exprs, root, _)) = self.build_terms(&blk.body, &uparams) else { return false };
        if !self.same_prelude_term(dty, root) {
            return false;
        }
        let Some(ind) = self.env.induct(name) else { return false };
        if ind.num_params != num_params
            || ind.num_indices != num_indices
            || ind.num_nested != num_nested
            || ind.flags != flags
            || ind.all.len() != 1
            || ind.all[0] != name
            || ind.ctors.len() != nctors
        {
            return false;
        }
        let ctor_names = ind.ctors.clone();
        let mut pos = 12usize;
        for i in 0..nctors {
            if pos + 5 > h.len() {
                return false;
            }
            let cname = self.dotted_lean(h[pos]);
            let cidx = match parse_u32(h[pos + 1]) {
                Some(x) => x,
                None => return false,
            };
            let cnp = match parse_u32(h[pos + 2]) {
                Some(x) => x,
                None => return false,
            };
            let cnf = match parse_u32(h[pos + 3]) {
                Some(x) => x,
                None => return false,
            };
            let cty_idx: usize = match parse_u32(h[pos + 4]) {
                Some(x) => x as usize,
                None => return false,
            };
            pos += 5;
            let Some(&cty) = exprs.get(cty_idx) else { return false };
            if ctor_names[i] != cname {
                return false;
            }
            let Some(cd) = self.env.get(cname) else { return false };
            let dty = cd.ty;
            if cd.uparams.len() != nup || !self.same_prelude_term(dty, cty) {
                return false;
            }
            let Some(c) = self.env.ctor(cname) else { return false };
            if c.induct != name || c.cidx != cidx || c.num_params != cnp || c.num_fields != cnf {
                return false;
            }
        }
        true
    }
}
