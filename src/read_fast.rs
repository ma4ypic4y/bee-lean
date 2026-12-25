//! Nearly all lines by template, in one loop (`lke_read_lines`): `app`, one handler for each pair of digit counts, `lam`
//! and `forallE`, constants, and names.
//!
//! Nothing here is believed. The pattern of 32 bytes only guesses which handler fits (`CLASS`). The handler compares
//! every byte of the line with what it has to be (a test changes each byte of each shape) and *collects* the
//! differences in a register; the line's own number is not parsed but compared with the text of the running count. The
//! collected differences are looked at when the run of such lines ends, before anybody uses a node. If there is one,
//! all lines of the run are taken back and read again with the cursor (`read_line`) and the plain reader, which alone
//! refuses. Until then a handler may compute nonsense, but it cannot leave the tables: a child's id has at most 32
//! bits, and NODES, LPSETS and the hashes of copies can be read for all of them; a name's number is compared before
//! it is used; what is written goes to the run's own nodes and names, and there is room for as many as the bytes in
//! front of the loop can hold (`Fast::clear`, `Names::clear`).
//!
//! A child must be an earlier line: a record that is not there yet is zero and lacks F_OK, which is collected as well.
//! So nothing may be left in the record of a node that is not there. A handler writes to one node only, the next one
//! (`own`), after its last way out, and then counts it. The run that ends clears the next one all the same
//! (`Kernel::nothing_behind`), and the audit build looks before that whether there was something to clear.
//!
//! What the loop does not know it leaves to Rust (`run`) with nothing done: a constant whose list of levels stood in no
//! constant before or is longer than 14 bytes, or whose name is not declared with so many levels; a name whose text has
//! a backslash, a control character or a byte above 127, or whose hash is in the table. A list of levels is known by
//! all its bytes and their number (`list_key`). Names added by a run that is taken back stay interned and have no number
//! in the file.
use crate::facts::*;
use crate::heap::*;
use crate::kernel::*;
use crate::name::{FILE_NAMES, HASH, LIST_AT, NAMES_AT, NUM as NUM_NAME, STATE, TAB_AT};
use crate::read::Tables;
use crate::read_line::Cur;
use crate::read_window::Window;
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

type V = __m256i;
type W = __m128i;

// ------------------------------------------------------------------------------------------ the shapes and their
// constants class 0: none; 1 ..= 81: app, (digits of arg - 1) * 9 + digits of fn
const LAM0: u16 = 82; // default, implicit, the two long ones
const PI0: u16 = 85; // default, implicit, instImplicit; strictImplicit has no handler
const NINE: u16 = 10; // + NINE: the same, when numbers may have nine digits
/// A binder from its body on, `B,"name":N,"type":`: + (digits of B - 1) * 7 + digits of N - 1; at most 9 and 7 digits.
const BODY0: u16 = 100;
const BODY: usize = 63;
/// A constant: + (digits of the name - 1) * LISTS + bytes of the list of levels, at most 7 digits and LISTS - 1 bytes.
const CONST0: u16 = BODY0 + BODY as u16;
const LISTS: usize = 15;
const KINDS: [&[u8]; 4] = [b"default", b"implicit", b"instImplicit", b"strictImplicit"];

/// `{"app":{"arg":` has 14 bytes; the window a line is guessed from begins behind them.
const HEAD: usize = 14;
/// Added to a byte, this sets the top bit for what is above `9`: letters, `:`, `{`, `}`. Digits, quotes, commas,
/// newlines keep it clear.
const UP: u8 = 0x46;

const fn put<const N: usize>(mut to: [u8; N], at: usize, s: &[u8]) -> [u8; N] {
    let mut i = 0;
    while i < s.len() && at + i < N {
        to[at + i] = s[i];
        i += 1;
    }
    to
}
/// The window `ARG,"fn":FN},"ie":` byte by byte: the smallest byte allowed (with UP added), and how far above it a byte
/// may be.
const fn window(la: usize, lf: usize) -> ([u8; 32], [u8; 32]) {
    let (mut low, mut span) = ([0u8; 32], [255u8; 32]);
    let t = put(put([0u8; 32], la, b",\"fn\":"), la + 6 + lf, b"},\"ie\":");
    let mut i = 0;
    while i < la + 6 + lf + 7 {
        let f = la + 6;
        (low[i], span[i]) = if t[i] != 0 {
            (t[i] + UP, 0)
        } else if i == 0 && la > 1 || i == f && lf > 1 {
            (b'1' + UP, 8)
        } else {
            (b'0' + UP, 9)
        };
        i += 1;
    }
    (low, span)
}
/// `digits` without the one more: the number itself.
const fn plain(n: usize) -> [u8; 8] {
    let mut k = digits(n);
    if n > 0 {
        k[7] = b'0'
    }
    k
}
/// What to take from the last 8 bytes of a number of n digits: its digits, plus one in the last place (a node's id is
/// its number + 1). Subtracted with saturation, 255 gives 0.
const fn digits(n: usize) -> [u8; 8] {
    let mut k = [255u8; 8];
    let mut i = 0;
    while i < 8 {
        if i + n >= 8 {
            k[i] = if i == 7 { b'0' - 1 } else { b'0' }
        }
        i += 1;
    }
    k
}
const fn two(a: [u8; 8], b: [u8; 8]) -> [u8; 16] {
    put(put([0; 16], 0, &a), 8, &b)
}
/// The leading digits of 9-digit numbers into the low bytes of the dwords 2 (fn) and 3 (arg).
const fn leads(la: usize, lf: usize) -> [u8; 16] {
    let mut k = [0x80u8; 16];
    if lf == 9 {
        k[8] = (la + 6) as u8;
    }
    if la == 9 {
        k[12] = 0;
    }
    k
}
/// Fields of a record that are joined over the children, as a mask of bytes: `head` and `nargs` come from the function
/// alone. Of the flags the first child also shows F_TD, the other one F_OK. In the *sum* of the two both bits are set
/// exactly if both were there: 64 + 128 + 7 + 7 does not carry. So the AND of all sums of a run says whether every
/// child was a node, and no function one without td (`Run::ok`); and the new record has both flags from its children.
const fn joined(first: bool) -> [u8; 32] {
    let mut k = [0u8; 32];
    let mut i = 0;
    while i < 8 {
        k[i] = 255;
        i += 1
    }
    if first {
        k[20] = 255;
        k[21] = 255;
        k[22] = 255;
        k[23] = 255;
        k[30] = 255
    }
    k[26] = 255;
    k[27] = 255;
    k[29] = F_JOIN | if first { F_TD } else { F_OK };
    k[31] = 255;
    k
}
// LKE_APP packs this mask to zero words independently of validation.
const _: () = {
    let m = joined(false);
    let mut i = 0;
    while i < 32 {
        assert!(i32::from_le_bytes([m[i], m[i + 1], m[i + 2], m[i + 3]]) <= 0);
        i += 4;
    }
};
const fn record(tag: u8, nargs: u8) -> [u8; 32] {
    put([0; 32], 28, &[tag, 0, nargs, 0])
}

#[inline(always)]
fn v(b: [u8; 32]) -> V {
    unsafe { std::mem::transmute(b) }
}
#[inline(always)]
fn w(b: [u8; 16]) -> W {
    unsafe { std::mem::transmute(b) }
}
#[inline(always)]
unsafe fn load(p: *const u8) -> V {
    _mm256_loadu_si256(p as *const V)
}
#[inline(always)]
unsafe fn load16(p: *const u8) -> W {
    _mm_loadu_si128(p as *const W)
}
/// Two times 8 bytes.
#[inline(always)]
unsafe fn load88(a: *const u8, b: *const u8) -> W {
    let x = _mm_castsi128_pd(_mm_loadl_epi64(a as *const W));
    _mm_castpd_si128(_mm_loadh_pd(x, b as *const f64))
}
/// 16 bytes that are digits (0 .. 9, the last of eight up to 10) as two numbers times 4 (`NU`), twice.
#[inline(always)]
unsafe fn numbers4(d: W) -> W {
    let x = _mm_maddubs_epi16(d, _mm_set1_epi16(0x0214)); // 20, 2
    let x = _mm_madd_epi16(x, _mm_set1_epi32(0x0001_0064)); // 100, 1
    let x = _mm_packus_epi32(x, x);
    _mm_madd_epi16(x, _mm_set1_epi32(0x0002_4E20)) // 20000, 2
}
/// Eight digits times 10^8, times 4.
const LEAD: i32 = 400_000_000;

/// A value the compiler knows nothing about: it stays in a register, and what is loaded from memory becomes the
/// operand.
#[inline(always)]
fn opaque(mut x: V) -> V {
    unsafe { std::arch::asm!("/* {0} */", inout(ymm_reg) x, options(pure, nomem, nostack, preserves_flags)) }
    x
}

/// A run of template lines: everything that lives in registers. No address of it is ever taken, or it would live in
/// memory.
#[derive(Clone, Copy)]
struct Run {
    q: *const u8, // the line's window: HEAD bytes behind its begin
    own: u32,     // the next node
    // `Fast::steps`, so that a node's step stands at 8 times its id
    steps: *const u8,
    up: V,        // UP in every byte
    first: V,     // `joined(true)` and `joined(false)`
    other: V,
    li: usize, // digits of the running number

    // `},"ie":N}\n{"app":{"arg":` as it ends at a window's begin, N the last expression's number (see `text_of`)
    text: V,
    name_text: V, // the same for the lines with names, see `NameLines`
    bad: V,      // differences, all bytes count
    bad_text: V, // differences to `text`; the bytes in front of `},"ie":` do not count
    most: V,     // the binders' names: the largest number times 4, in the upper half
    sets: *mut Sets,
    names: u32, // names of the file so far, times 4
    ex: *mut Exprs,
}

impl Run {
    /// Compare the last line's number and end, and this line's begin, given what differs from an `app` in it.
    #[inline(always)]
    unsafe fn chain(&mut self, other: [u8; 32]) {
        let x = _mm256_xor_si256(_mm256_xor_si256(self.text, load(self.q.sub(32))), v(other));
        self.bad_text = _mm256_or_si256(self.bad_text, x);
    }
    /// The last line's number and end alone.
    #[inline(always)]
    unsafe fn last(&mut self) {
        let x = _mm256_xor_si256(self.text, load(self.q.sub(32)));
        let x = _mm256_and_si256(x, v(put([0; 32], 0, &[255; 32 - HEAD])));
        self.bad_text = _mm256_or_si256(self.bad_text, x);
    }
    /// The binders so far have names that are there. (Later there may be more.)
    #[inline(always)]
    unsafe fn named(&mut self) {
        let most = _mm256_extract_epi32::<4>(self.most) as u32;
        if most >= self.names {
            self.bad = _mm256_set1_epi8(-1)
        }
    }
    #[inline(always)]
    unsafe fn differ16(&mut self, p: *const u8, s: [u8; 16]) {
        self.bad = _mm256_or_si256(self.bad, _mm256_zextsi128_si256(_mm_xor_si128(load16(p), w(s))));
    }
    /// `text` gets the number of the next node.
    #[inline(always)]
    unsafe fn count(&mut self) {
        self.text = _mm256_add_epi8(self.text, *(self.steps.wrapping_add(self.own as usize * 8) as *const V));
    }
    #[inline(always)]
    fn node(&self) -> *mut u8 {
        const { assert!(NU == 4) }
        rec(self.own) as *mut u8
    }
    #[inline(always)]
    unsafe fn set_union(&mut self, x: usize, y: usize) {
        let (a, b) = (*(LPSETS.byte_add(x)), *(LPSETS.byte_add(y)));
        if a == 0 || b == 0 {
            self.bad = _mm256_set1_epi8(-1)
        }
        *lps(self.own) = if a & b & 0x8000_0000 != 0 { a & b } else { (*self.sets).union_words(a, b) };
    }

    /// `app`, `lam` and `forallE` lines as long as they come: see `lke_read_lines` below. The answer: why it stopped,
    /// and the two words of `MISS` (the first << 32 | the second).
    #[inline(always)]
    unsafe fn lines(&mut self, chain: bool) -> (u32, u64) {
        let (mut why, mut key) = (chain as u32, 0u64);
        // the loop writes names and counts them, all it needs for that lies in `NAME_LINES` and `STATE`
        std::arch::asm!(
            "call {lines}",
            lines = sym lke_read_lines,
            inout("eax") why, out("ecx") _, out("rdx") key,
            inout("rdi") self.q, inout("esi") self.own, inout("r8d") self.names, in("r9") self.steps, in("r10") self.li,
            in("r11") NODES, inout("r12") LPSETS => _, out("r13") _, in("r14") CLASS, in("r15") crate::alike::HASH_AT,
            in("ymm8") self.other, in("ymm9") self.first, in("ymm10") self.up,
            out("ymm11") _, inout("ymm12") self.most, inout("ymm13") self.bad_text, inout("ymm14") self.bad, inout("ymm15") self.text,
            inout("ymm7") self.name_text,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm4") _, out("ymm5") _, out("ymm6") _,
        );
        (why, key)
    }
    /// `{"ie":I,"lam":{"binderInfo":"default","body":B,"name":N,"type":T}}`, KIND as in `KINDS`; 2: one of the two long
    /// ones.
    #[inline(always)]
    unsafe fn lam<const KIND: usize>(&mut self, chain: &mut bool) {
        let p = self.q.sub(HEAD);
        if *chain {
            self.last()
        }
        *chain = false;
        self.count();
        // the number stands where `text` has it when the window ends 16 bytes behind it
        let (li, at) = (self.li, p.add(self.li + 6));
        let x = _mm256_xor_si256(load(at.sub(16)), self.text);
        let x = _mm256_xor_si256(x, *LAM_TEXT.0.as_ptr().add(li).cast::<V>());
        self.bad = _mm256_or_si256(self.bad, _mm256_and_si256(x, *LAM_MASK.0.as_ptr().add(li).cast::<V>()));
        let k = if KIND == 2 { 12 + 2 * (*at.add(22) == b's') as usize } else { KINDS[KIND].len() };
        let b = at.add(22 + k + 9);
        self.binder::<LAM>(b, k);
        self.q = self.q.add(HEAD);
        self.own += NU;
    }
    /// `{"forallE":{"binderInfo":"default","body":B,"name":N,"type":T},"ie":I}`.
    #[inline(always)]
    unsafe fn pi<const KIND: usize>(&mut self, chain: &mut bool) {
        if *chain {
            self.chain(const { against(PI_BEGIN) })
        } else {
            self.differ16(self.q.sub(16), PI_BEGIN)
        }
        *chain = true;
        self.count();
        let k = KINDS[KIND].len();
        let b = self.q.add(12 + k + 9);
        if KIND >= 2 {
            self.differ16(self.q, INST)
        } // "strictImplicit" is left to the cursor
        self.binder::<PI>(b, k);
        self.q = self.q.add(self.li + 9 - 3 + HEAD);
        self.own += NU;
    }
    /// `{"const":{"name":N,"us":[L]},"ie":I}` where the loop has not L at hand, or nothing with that name and as many
    /// levels is declared. False: nothing was done.
    #[cold]
    #[inline(never)]
    unsafe fn constant(&mut self, k: &mut Kernel, t: &mut Tables, chain: bool) -> bool {
        let mut c = Cur(self.q);
        // CONST ends in front of these three
        if !c.is(b"e\":") {
            return false;
        }
        let Some(name) = c.num() else { return false };
        if name >= self.names >> 2 || !c.is(b",\"us\":") {
            return false;
        }
        let from = c.0;
        let Some((us, len, set)) = k.level_list_of(&t.levels, &mut c) else { return false };
        let lp = set != 0;
        let word = k.facts.lp.encode(set, true);
        // the record but for name, type and head
        let r = Rec { b: us, tag: CONST, flags: F_OK | F_TD | if lp { F_LP } else { 0 }, work: lp as u8, ..Rec::default() };
        let bytes = c.0 as usize - from as usize - 2;
        if bytes < LISTS {
            let (key, slot) = list_key(from.add(1), bytes);
            *list_at(bytes, slot) = List { r, key, set: word, len, _pad: [0; 2] };
        }
        if chain {
            self.chain(const { against(CONST_BEGIN) })
        } else {
            self.differ16(self.q.sub(16), CONST_BEGIN)
        }
        self.count();
        let own = self.own;
        let name = *(LIST_AT as *const NameId).add(name as usize);
        crate::info::early(name);
        let i = crate::info::inf(name);
        if i.kind == crate::info::K_NONE && k.facts.unknown == 0 {
            k.facts.unknown = own
        }
        let td = if i.kind != crate::info::K_NONE && len == i.nup { i.ty } else { 0 };
        let flags = r.flags | i.hint & F_BIG; // not in the list's record: other constants have the same list
        *(self.node() as *mut Rec) = Rec { a: name, c: td, head: own, flags, ..r };
        *lps(own) = word;
        k.ex.enter(own);
        crate::alike::hash_node(own);
        self.q = c.0.add(self.li + 9 + HEAD);
        self.own += NU;
        true
    }
    /// The rest of a binder's line from the number of the body at b on; k: length of the kind. Leaves q behind the
    /// type's digits, + 3.
    #[inline(always)]
    unsafe fn binder<const TAG: u8>(&mut self, b: *const u8, k: usize) {
        // `:{"binderInfo":"default","body":`
        let x = _mm256_xor_si256(load(b.sub(32)), *KIND_TEXT.0.as_ptr().add(k).cast::<V>());
        self.bad = _mm256_or_si256(self.bad, x);
        // where the three numbers end
        let is_digit = |x: V| {
            _mm256_movemask_epi8(_mm256_cmpgt_epi8(
                _mm256_add_epi8(self.up, x),
                _mm256_set1_epi8((b'0' + UP - 1) as i8),
            )) as u32
        };
        let no = !(is_digit(load(b)) as u64 | (is_digit(load(b.add(32))) as u64) << 32);
        let lb = _tzcnt_u64(no) as usize;
        let ln = _tzcnt_u64(no >> ((lb + 8) & 63)) as usize;
        let sn = lb + 8;
        let st = sn + ln + 8;
        let lt = _tzcnt_u64(no >> (st & 63)) as usize;
        let e = st + lt;
        let differ = ((b.add(lb) as *const u64).read_unaligned() ^ u64::from_le_bytes(*b",\"name\":"))
            | ((b.add(sn + ln) as *const u64).read_unaligned() ^ u64::from_le_bytes(*b",\"type\":"));
        // `}}\n`; behind a `forallE` stands `},"ie":`, which `text` has
        let differ = if TAG == LAM {
            differ | ((b.add(e) as *const u32).read_unaligned() as u64 & 0xFF_FFFF ^ 0x0A_7D7D)
        } else {
            differ
        };
        // the numbers: type and body as in the record, and the name
        let t = &DIGITS.0;
        let d = load88(b.add(e).sub(8), b.add(lb).sub(8));
        let key = load88(t.as_ptr().add(lt) as *const u8, t.as_ptr().add(lb) as *const u8);
        let mut n = numbers4(_mm_subs_epu8(d, key));
        let d = _mm_loadl_epi64(b.add(sn + ln).sub(8) as *const W);
        let key = _mm_loadl_epi64(t.as_ptr().add(ln) as *const W);
        let name = _mm_cvtsi128_si32(numbers4(_mm_subs_epu8(d, key))) as u32;
        if self.li == 9 {
            let lead =
                |at: usize, n: usize| if n == 9 { (*b.add(at) as i32 - b'0' as i32).wrapping_mul(LEAD) } else { 0 };
            n = _mm_add_epi32(n, _mm_setr_epi32(lead(st, lt), lead(0, lb), lead(st, lt), lead(0, lb)));
        }
        let (ty, body) = (_mm_cvtsi128_si32(n) as u32, _mm_extract_epi32::<1>(n) as u32);
        // a number of n digits is at least 10^(n - 1); no number has 0 digits, or 10
        let least = |n: usize| *LEAST.as_ptr().add(n);
        let small = ty < least(lt) || body < least(lb) || name < least(ln) || name > self.names;
        self.bad = _mm256_or_si256(self.bad, _mm256_zextsi128_si256(_mm_cvtsi64_si128((differ | small as u64) as i64)));
        // the record
        let (f, a) = (ty as usize, body as usize);
        let (pf, pa) = ((NODES as *const u8).add(f * 8), (NODES as *const u8).add(a * 8));
        let own = self.own;
        let p = self.node();
        if *pa.add(29) & F_WIDE != 0 {
            // The input has not been validated yet. Child indices can refer
            // to this very slot. Read both before writing, even on failure.
            let domain = (pf as *const Rec).read_unaligned();
            let value = (pa as *const Rec).read_unaligned();
            wide(&mut *(p as *mut Rec), &domain, &value, TAG);
            // A forward reference or a saturated span needs the cursor.
            if ty >= own || body >= own || value.range >= RANGE_MAX {
                self.bad = _mm256_set1_epi8(-1)
            }
        } else {
            // the type may be a node without td: of the first child, too, F_OK is asked, and moved to the place of F_TD
            let x = _mm256_and_si256(self.other, load(pf));
            let x = _mm256_subs_epu8(x, v(put([0; 32], 29, &[F_TD])));
            let y = _mm256_and_si256(self.other, load(pa));
            let y = _mm256_srlv_epi64(y, _mm256_setr_epi64x(1, 0, 0, 0));
            let y = _mm256_subs_epu16(y, v(put([0; 32], 26, &[1])));
            let (or, max, sum) = (_mm256_or_si256(x, y), _mm256_max_epu16(x, y), _mm256_adds_epu8(x, y));
            let r = _mm256_blend_epi16::<0x80>(_mm256_blend_epi32::<0x40>(or, max), sum);
            let r = _mm256_adds_epu8(r, v(const { record(TAG, 0) }));
            _mm256_storeu_si256(p as *mut V, r);
            let r = &mut *(p as *mut Rec);
            r.work = if r.range == 0 && r.flags & F_LP == 0 { 0 } else { r.work.saturating_add(1) };
        }
        (p.add(8) as *mut u64).write_unaligned(_mm_cvtsi128_si64(n) as u64);
        *(p.add(20) as *mut u32) = own;
        self.set_union(f, a);
        (*self.ex).enter(own);
        crate::alike::hash_node(own);
        self.q = b.add(e + 3);
    }
}
/// What a line's begin has against the one of an `app`, in the place of `text` where that stands.
const fn against(begin: [u8; 16]) -> [u8; 32] {
    let a = *b"}\n{\"app\":{\"arg\":";
    let (mut o, mut i) = ([0; 32], 0);
    while i < 16 {
        o[16 + i] = a[i] ^ begin[i];
        i += 1
    }
    o
}
/// `text` with this number, and how many digits it has.
fn text_of(next: u32) -> ([u8; 32], usize) {
    let mut t = put(put([0; 32], 32 - HEAD - 2, b"}\n"), 32 - HEAD, b"{\"app\":{\"arg\":");
    let at = number_at(&mut t, next);
    (put(t, at - 7, b"},\"ie\":"), 32 - HEAD - 2 - at)
}
/// The digits of n, the last one where `step` has it; where they begin.
fn number_at(t: &mut [u8; 32], mut n: u32) -> usize {
    let mut at = 32 - HEAD - 2;
    loop {
        at -= 1;
        t[at] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            return at;
        }
    }
}
/// `{"in":N,"str":{"pre":` for the lines with names, and how many digits N has.
fn name_text_of(next: u32) -> ([u8; 32], usize) {
    let mut t = put([0; 32], 32 - HEAD - 2, STR);
    let at = number_at(&mut t, next);
    (put(t, at - 6, b"{\"in\":"), 32 - HEAD - 2 - at)
}
/// What `text` gets in front of the line with the number n: a 9 in each place where n has a zero at the end becomes 0,
/// and the digit before them is one more.
const fn step(mut n: u32) -> [u8; 32] {
    let (mut t, mut at) = ([0; 32], 32 - HEAD - 3);
    while n % 10 == 0 && at > 0 {
        t[at] = 247;
        at -= 1;
        n /= 10
    }
    t[at] = 1;
    t
}
/// By digits of the running number: the bytes of `text` that count, from `},"ie":` on.
static FROM: [[u8; 32]; 10] = {
    let (mut t, mut li) = ([[0; 32]; 10], 1);
    while li < 10 {
        let mut i = 9 - li;
        while i < 32 {
            t[li][i] = 255;
            i += 1
        }
        li += 1;
    }
    t
};
/// So many numbers from `Count::base` on have their `step` at hand, and a run reads no more lines: so no line asks
/// whether it is the last one. Enough for all lines of a window, wherever in the first `ROUND` it begins; the tiny
/// build has to stop within its windows (`Kernel::read_fast`).
const STEPS: usize = if cfg!(tiny) { 1100 } else { crate::read_window::SIZE / SHORT_NAME + 1 + ROUND };
/// `base` is a multiple of this: only the steps of its multiples change with it.
const ROUND: usize = 1000;
/// A template line has at least so many bytes besides the digits of its own number: `{"app":{"arg":1,"fn":1},"ie":}` and
/// the newline.
const SHORT: usize = 31;
/// The same for a line with a name, also one the loop takes for one.
pub const SHORT_NAME: usize = 26;

/// A binder whose body has loose variables beyond the mask.
#[cold]
#[inline(never)]
fn wide(to: &mut Rec, f: &Rec, x: &Rec, tag: u8) {
    let under = x.mask >> 1 | if x.range > 64 { 1 << 63 } else { 0 };
    let range = f.range.max(x.range.saturating_sub(1));
    let flags = (f.flags | x.flags) & F_JOIN;
    let work = if range == 0 && flags & F_LP == 0 { 0 } else { f.work.saturating_add(x.work).saturating_add(1) };
    *to = Rec { mask: f.mask | under, range, flags: flags | F_OK | F_TD, work, tag, ..Rec::default() };
}

// ------------------------------------------------------------------------------------------ the loop for `app`, `lam`
// and `forallE`
/// Why it stopped: a class of the next line that has no handler here, or one of these.
// a binder with a wide body, or numbers that no handler fits: the line is to be read as if nothing had been done
const AGAIN: u32 = 0xFFFD;
// a line with a name that the loop leaves to the cursor; nothing was done
const NAME: u32 = 0xFFFE;
// the union of the two sets is not at hand: the next node has its record, but no set, and is not in the table
const MISS: u32 = 0xFFFF;
/// Added to these: the last line's number and end are owed.
const CHAIN: u32 = 1 << 16;

/// For the assembler loop: the slots of the table of the file's nodes, less one. One thread reads.
static MASK: AtomicU32 = AtomicU32::new(0);
/// Where `Sets::unions` lies.
static mut UNIONS_AT: *const crate::facts::Union = std::ptr::null();

static LOW: Table<[[u8; 32]; 81]> = Table(windows(0));
static SPAN: Table<[[u8; 32]; 81]> = Table(windows(1));
/// 32 bytes: fn's and arg's digit counts, then the upper lane for the constant in `ymm10` (UP = 0x46): bytes 16..23
/// give 0 (0x46 - 255 saturates), bytes 24..31 give 00016384 with the last digit + 1, so the chain makes 4 * 16385 =
/// APP | 1 << 16 in dword 7 (`LKE_APP`).
static ENDS: Table<[[u8; 32]; 81]> = {
    let (mut t, mut i) = ([[0u8; 32]; 81], 0);
    let want = [0u8, 0, 0, 1, 6, 3, 8, 5];
    while i < 81 {
        let (a, b) = (digits(i % 9 + 1), digits(i / 9 + 1));
        let mut k = 0;
        while k < 8 {
            t[i][k] = a[k];
            t[i][8 + k] = b[k];
            t[i][16 + k] = 255;
            t[i][24 + k] = 0x46 - want[k];
            k += 1;
        }
        i += 1
    }
    Table(t)
};
static LEADS: Table<[[u8; 16]; 81]> = {
    let (mut t, mut i) = ([[0; 16]; 81], 0);
    while i < 81 {
        t[i] = leads(i / 9 + 1, i % 9 + 1);
        i += 1
    }
    Table(t)
};
const fn windows(which: usize) -> [[u8; 32]; 81] {
    let (mut t, mut i) = ([[0; 32]; 81], 0);
    while i < 81 {
        let w = window(i / 9 + 1, i % 9 + 1);
        t[i] = if which == 0 { w.0 } else { w.1 };
        i += 1;
    }
    t
}
/// Constants of the handlers, 16 bytes each.
static K: Table<[[u8; 16]; 30]> = Table([
    words([0x0214; 8]),                              // 0: digits by 20 and 2
    words([100, 1, 100, 1, 100, 1, 100, 1]),         // 16
    words([20000, 2, 20000, 2, 20000, 2, 20000, 2]), // 32
    *b"}\n{\"app\":{\"arg\":",                       // 48
    [0; 16],
    put([0; 16], 12, &[APP, 0, 1, 0]), // 64: `record(APP, 1)`
    [b'0'; 16],                        // 96
    words([
        LEAD as u16,
        (LEAD >> 16) as u16,
        LEAD as u16,
        (LEAD >> 16) as u16,
        LEAD as u16,
        (LEAD >> 16) as u16,
        LEAD as u16,
        (LEAD >> 16) as u16,
    ]), // 112
    half(&against(PI_BEGIN), 0),
    half(&against(PI_BEGIN), 1), // 128
    PI_BEGIN,
    INST, // 160, 176
    [255; 16],
    [255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // 192: see `Run::last`
    words([0x0214; 8]),
    words([0x0214; 8]), // 224
    words([100, 1, 100, 1, 100, 1, 100, 1]),
    words([100, 1, 100, 1, 100, 1, 100, 1]), // 256
    words([20000, 2, 20000, 2, 20000, 2, 20000, 2]),
    words([20000, 2, 20000, 2, 20000, 2, 20000, 2]), // 288
    [0; 16],
    put([0; 16], 13, &[F_TD]), // 320
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0; 16], // 352
    [0; 16],
    put([0; 16], 10, &[1]), // 384
    [0; 16],
    put([0; 16], 12, &[PI, 0, 0, 1]), // 416: `record`, and one more work
    [0; 16],
    put([0; 16], 12, &[LAM, 0, 0, 1]), // 448
]);
const PI_BEGIN: [u8; 16] = *b"}\n{\"forallE\":{\"b";
/// What follows it with the longest kind: `KIND_TEXT` is 32 bytes up to the body and begins one byte too late there.
const INST: [u8; 16] = *b"inderInfo\":\"inst";
const fn half(x: &[u8; 32], n: usize) -> [u8; 16] {
    let (mut b, mut i) = ([0; 16], 0);
    while i < 16 {
        b[i] = x[16 * n + i];
        i += 1
    }
    b
}
/// By digits of a body's and a name's number: the smallest bytes and the spans of `B,"name":N,"type":`, as in `window`.
static BODIES: Table<[[[u8; 32]; 2]; BODY]> = {
    let (mut t, mut k) = ([[[0; 32]; 2]; BODY], 0);
    while k < BODY {
        let (b, n) = (k / 7 + 1, k % 7 + 1);
        let c = put(put([0u8; 32], b, b",\"name\":"), b + 8 + n, b",\"type\":");
        let mut i = 0;
        while i < 32 {
            let m = b + 8;
            let end = m + n + 8;
            (t[k][0][i], t[k][1][i]) = if i >= end {
                (0, 255)
            } else if c[i] != 0 {
                (c[i] + UP, 0)
            } else if i == 0 && b > 1 || i == m && n > 1 {
                (b'1' + UP, 8)
            } else {
                (b'0' + UP, 9)
            };
            i += 1;
        }
        k += 1;
    }
    Table(t)
};
/// By digits of a type's number, for `forallE` and then for `lam`: the smallest bytes and the spans of the number and
/// what must follow. A number of 0 or more than MOST digits is asked for what its count excludes. (After a `forallE` the
/// rest is compared with `text`.)
static TYPES: Table<[[[[u8; 16]; 2]; 66]; 2]> = Table([types::<8>(), types::<9>()]);
const fn types<const MOST: usize>() -> [[[u8; 16]; 2]; 66] {
    let (mut t, mut k) = ([[[0; 16], [255; 16]]; 66], 0);
    while k < 66 {
        let (n, lam) = (k % 33, k >= 33);
        if n == 0 || n > MOST {
            (t[k][0][0], t[k][1][0]) = if n == 0 { (b'0' + UP, 9) } else { (b'}'.wrapping_add(UP), 0) };
        } else {
            let mut i = 0;
            while i < n {
                (t[k][0][i], t[k][1][i]) = if i == 0 && n > 1 { (b'1' + UP, 8) } else { (b'0' + UP, 9) };
                i += 1;
            }
            (t[k][0][n], t[k][1][n]) = (b'}'.wrapping_add(UP), 0);
            if lam {
                (t[k][0][n + 1], t[k][1][n + 1]) = (b'}'.wrapping_add(UP), 0);
                (t[k][0][n + 2], t[k][1][n + 2]) = (b'\n' + UP, 0);
            }
        }
        k += 1;
    }
    t
}
/// `digits` of type, body and name: by digits of body and name (320 bytes a step), then of the type (32 bytes a step;
/// past 9 anything will do).
static THREE: Table<[[u8; 32]; BODY * 10 + 33]> = {
    let (mut t, mut k) = ([[255; 32]; BODY * 10 + 33], 0);
    while k < BODY * 10 {
        let (i, n) = (k / 10, k % 10);
        let mut name = digits(i % 7 + 1);
        name[7] = b'0';
        t[k] = put(put(put([255; 32], 0, &digits(n)), 8, &digits(i / 7 + 1)), 16, &name);
        k += 1;
    }
    Table(t)
};
/// The first of a type's nine digits, by their number: '0' in the bytes 0 and 8, where that counts. And of a body's.
static LEAD9: Table<[[u8; 32]; 34]> = {
    let mut t = [[255; 32]; 34];
    t[9] = put(put(t[9], 0, b"0"), 8, b"0");
    t[33] = put(put(t[33], 4, b"0"), 12, b"0");
    Table(t)
};
/// `plain` by number of digits; what is no number is refused elsewhere.
static PLAIN: Table<[[u8; 32]; 33]> = {
    let (mut t, mut n) = ([[255; 32]; 33], 1);
    while n < 33 {
        t[n] = put(t[n], 0, &plain(n));
        n += 1
    }
    Table(t)
};
/// The smallest bytes and the spans of a number of n digits with `then` behind it. Where the first letter behind a
/// number stands says how long it is, so n may be anything: 0 or more than `most` digits are asked for what they are not.
const fn numeral<const W: usize>(n: usize, most: usize, then: &[u8]) -> ([u8; W], [u8; W]) {
    let (mut low, mut span) = ([0; W], [255; W]);
    if n > most {
        (low[0], span[0]) = (b'}'.wrapping_add(UP), 0);
        return (low, span);
    }
    let mut i = 0;
    while i < n + then.len() {
        (low[i], span[i]) = if i >= n {
            (then[i - n].wrapping_add(UP), 0)
        } else if i == 0 && n > 1 {
            (b'1' + UP, 8)
        } else {
            (b'0' + UP, 9)
        };
        i += 1
    }
    (low, span)
}
/// What refuses every line: the letter at `at` is to be a digit.
const fn no<const W: usize>(at: usize) -> ([u8; W], [u8; W]) {
    let (mut low, mut span) = ([0; W], [255; W]);
    (low[at], span[at]) = (b'0' + UP, 9);
    (low, span)
}
/// By where the first letter stands in `P,"str":"`: smallest bytes, spans, `plain`.
static PRES: Table<[[[u8; 16]; 4]; 33]> = {
    let (mut t, mut k) = ([[[0; 16]; 4]; 33], 0);
    while k < 33 {
        let (low, span) = if k < 3 { no(k) } else { numeral(k - 2, 7, b",\"str\":\"") };
        t[k] = [low, span, two(plain(if k < 3 { 0 } else { k - 2 }), [255; 8]), [0; 16]];
        k += 1
    }
    Table(t)
};
/// By where the first letter stands in `I,"pre":`: smallest bytes and spans.
static NUMS: Table<[[[u8; 32]; 2]; 33]> = {
    let (mut t, mut k) = ([[[0; 32]; 2]; 33], 0);
    while k < 33 {
        let (low, span) = if k < 3 { no(k) } else { numeral(k - 2, 25, b",\"pre\":") };
        t[k] = [low, span];
        k += 1
    }
    Table(t)
};
/// By digits of the name and bytes of the list: `e":N,"us":[L]`. Of L nothing is asked here, it is compared with a list
/// that was read.
static CONSTS: Table<[[[u8; 32]; 2]; 7 * LISTS]> = {
    let (mut t, mut k) = ([[[0; 32], [255; 32]]; 7 * LISTS], 0);
    while k < 7 * LISTS {
        let (n, l) = (k / LISTS + 1, k % LISTS);
        let c = put(put(put([0; 32], 0, b"e\":"), 3 + n, b",\"us\":["), 10 + n + l, b"]");
        let mut i = 0;
        while i < 32 {
            if c[i] != 0 {
                (t[k][0][i], t[k][1][i]) = (c[i].wrapping_add(UP), 0)
            } else if i < 3 + n {
                (t[k][0][i], t[k][1][i]) = if i == 3 && n > 1 { (b'1' + UP, 8) } else { (b'0' + UP, 9) }
            }
            i += 1
        }
        k += 1
    }
    Table(t)
};
const CONST_BEGIN: [u8; 16] = *b"}\n{\"const\":{\"nam";
/// What it has against an `app`, and itself.
static AGAINST_CONST: Table<([u8; 32], [u8; 16])> = Table((against(CONST_BEGIN), CONST_BEGIN));

/// Lists of levels by their text, by the number of its bytes: 512 slots each.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct List {
    r: Rec, // of a constant with this list, without name, type and head
    key: [u64; 2], // `list_key`
    set: u32, // its parameters, as `lpset`
    len: u32,
    _pad: [u32; 2],
}
const LIST_SLOTS: usize = if cfg!(tiny) { 2 } else { 512 };
struct Lists(std::cell::UnsafeCell<[[List; LIST_SLOTS]; LISTS]>);
unsafe impl Sync for Lists {}
static LIST_TABLE: Lists = {
    // a letter is in no list: the loop's pattern has none there
    const NO: u64 = u64::from_le_bytes(*b"no list!");
    let r = Rec { mask: 0, a: 0, b: 0, c: 0, head: 0, cell: 0, range: 0, tag: 0, flags: 0, nargs: 0, work: 0 };
    Lists(std::cell::UnsafeCell::new([[List { r, key: [NO; 2], set: 0, len: 0, _pad: [0; 2] }; LIST_SLOTS]; LISTS]))
};
const MIX: u64 = 0x3C6E_F35F;
/// All bytes of a list's text of n bytes, its last ones in the upper bytes of a word (of the second word, too, if it has
/// more than eight); and its slot. The loop has the same function.
unsafe fn list_key(p: *const u8, n: usize) -> ([u64; 2], usize) {
    let word = |i: usize| (p.add(i) as *const u64).read_unaligned();
    let slot = |h: u64| (h >> (64 - LIST_SLOTS.trailing_zeros())) as usize;
    match n {
        0 => ([0; 2], 0),
        1..=8 => {
            let a = word(0) << (8 * (8 - n));
            ([a, 0], slot(a.wrapping_mul(MIX)))
        }
        _ => {
            let (a, b) = (word(0), word(n - 8));
            ([a, b], slot(a.wrapping_mul(MIX).wrapping_add(b).wrapping_mul(MIX)))
        }
    }
}
unsafe fn list_at(bytes: usize, slot: usize) -> *mut List {
    &mut (*LIST_TABLE.0.get())[bytes][slot]
}
/// What the loop wants to know about lines with names; one thread reads.
#[repr(C, align(32))]
struct NameLines {
    from: [u8; 32],     // the bytes of `name_text_of` that count
    from_num: [u8; 32], // the same before `NUM`
    digits: u64,        // of the running number
    steps: *const u8,   // `Steps` for the running number, moved so that a number's step stands at 32 times it
}
struct SharedLines(std::cell::UnsafeCell<NameLines>);
unsafe impl Sync for SharedLines {}
static NAME_LINES: SharedLines =
    SharedLines(std::cell::UnsafeCell::new(NameLines { from: [0; 32], from_num: [0; 32], digits: 0, steps: std::ptr::null() }));
/// The bytes that end a text: control characters, `"`, a backslash, and all above 127, which the cursor looks at.
static ENDS_TEXT: Table<[u8; 16]> = Table(put([0; 16], 0, &[1, 0x1F, b'"', b'"', b'\\', b'\\', 0x80, 0xFF]));
static NUM_LINE: Table<[u8; 32]> = Table({
    let (mut x, mut i) = ([0; 32], 0);
    while i < NUM.len() {
        x[16 + i] = STR[i] ^ NUM[i];
        i += 1
    }
    x
});
const fn words(w: [u16; 8]) -> [u8; 16] {
    let (mut b, mut i) = ([0; 16], 0);
    while i < 8 {
        b[2 * i] = w[i] as u8;
        b[2 * i + 1] = (w[i] >> 8) as u8;
        i += 1;
    }
    b
}

extern "C" {
    fn lke_read_lines();
}
// One handler for each pair of digit counts, 41 instructions each with the jump to the next (counted here, not by the
// machine). The compiler made 80 of the same steps: it moves what 81 branches have in common to one place, and pays
// with registers.
//   rdi q   ebx the next node   r8d names of the file, times 4   r9 steps   r10 li   r11 NODES   r12 LPSETS   r13 scratch   r14 CLASS
//   r15 the hashes of copies (`alike::hash_of`)   rbp FTAB   ymm7 name_text   rax 0 (for `cmpxchg`), rsi scratch (32 times li in `LKE_LAM`)
//   ymm8 other   ymm9 first   ymm10 up   ymm13 bad_text   ymm14 bad   ymm15 text
std::arch::global_asm!(
    ".macro LKE_NEXT table",
    "  vpaddb ymm0, ymm10, [rdi]", // the pattern of the next window
    "  vpmovmskb edx, ymm0",
    "  movzx edx, word ptr [r14 + rdx*2]",
    "  jmp qword ptr [\\table + rdx*8]",
    ".endm",
    // the end of a line: the words of the two children, a in rsi and b in rcx; the node enters the table, see
    // `Exprs::enter`. Both plain: their AND is the complement of the union of their sets, and the node is plain too
    // (there, with td). Else `rare`, once for all handlers, ending with the same steps. rax is 0 here: `cmpxchg`
    // tests the slot and fills it in one instruction
    ".macro LKE_SETS tag, state",
    "  mov edx, [r12 + rsi]",
    "  and edx, [r12 + rcx]",
    "  jns .Llke_sets_\\state",
    "  mov [r12 + rbx], edx",
    // rcx is b here: the seed of the hash (`heap::hash`), no tag needed
    "  LKE_ENTER \\state",
    ".endm",
    ".macro LKE_ENTER state, constant=0",
    "  crc32 rcx, qword ptr [r11 + rbx*8 + 8]",
    ".if \\constant", // the place in the table is a hash of its name and levels: this one, too
    "  mov [r15 + rbx], ecx",
    ".endif",
    "  and ecx, dword ptr [{MASK}]",
    "  cmpxchg dword ptr [rbp + rcx*4], ebx",
    "  jne .Llke_taken_\\state",
    "  LKE_DONE \\state",
    ".endm",
    // After committing to a node, classify the next window in parallel with
    // this node's dependent reads. Keep ymm0 and r13 live through LKE_RARE,
    // including occupied slots. MISS discards both and returns to Rust.
    ".macro LKE_LOOK",
    "  vpaddb ymm0, ymm10, [rdi]",
    "  vpmovmskb r13d, ymm0",
    "  movzx r13d, word ptr [r14 + r13*2]",
    ".endm",
    ".macro LKE_DONE state",
    "  add ebx, 4",
    "  jmp qword ptr [.Llke_\\state\\()_t + r13*8]",
    ".endm",
    ".macro LKE_LEAVE",
    "  mov esi, ebx",
    "  pop rbp",
    "  pop rbx",
    "  ret",
    ".endm",
    // the hash by which copies of a node are looked for, from those of the children, a in rsi and b in rcx: `alike::hash_of`
    ".macro LKE_HASH mix",
    "  imul edx, [r15 + rsi], \\mix",
    "  crc32 edx, dword ptr [r15 + rcx]",
    "  mov [r15 + rbx], edx",
    ".endm",
    ".macro LKE_RARE state",
    ".Llke_sets_\\state:", // not both plain: the two words decide (edx: their AND)
    // Keep b in rcx for LKE_ENTER. Both loads zero-extend. If both
    // have td and x == y or either word is -1, x & y already equals the
    // selected word (x, y or x respectively). Without td use the full key.
    "  mov eax, [r12 + rsi]",
    "  mov esi, [r12 + rcx]",
    "  test edx, 0x40000000",
    "  jz 6f",
    "  cmp esi, eax",
    "  je 7f",
    "  cmp esi, -1",
    "  je 7f",
    "  cmp eax, -1",
    "  je 7f",
    "6:",
    "  shl rax, 32", // zero CRC32 seed
    "  lea rdx, [rax + rsi]",
    "  crc32 rax, rdx",
    "  and eax, {UNIONS} - 1",
    "  shl eax, 4",
    "  add rax, [{UNIONS_AT}]",
    "  cmp rdx, [rax]",
    "  jne 8f",
    "  mov edx, [rax + 8]",
    "7:",
    "  mov [r12 + rbx], edx",
    "  xor eax, eax",
    "  LKE_ENTER \\state",
    "8:",
    "  mov eax, {MISS}", // rdx is the key of the two words
    ".Llke_leave_\\state:",
    ".ifc \\state, chain",
    "  add eax, {CHAIN}",
    ".endif",
    "  LKE_LEAVE",
    // the slot rcx has a node already: the next free one, unless one on the way says the same as this node. Then the
    // file repeats itself; the run counts as wrong, and the cursor finds the same (`Exprs::enter`)
    ".Llke_taken_\\state:", // eax: the node the slot had; ecx: the slot
    "  mov rdx, [r11 + rbx*8 + 8]",
    "2:",
    "  cmp rdx, [r11 + rax*8 + 8]",
    "  je 5f",
    "3:",
    // FTAB has a power of two slots, at least 2^16. No wrap within
    // a 256-slot block. At its edge probe one slot using the real mask.
    // Every occupied slot still gets the full pair and tag comparison.
    "  cmp cl, 251",
    "  ja 4f",
    "  xor eax, eax",
    "  cmpxchg dword ptr [rbp + rcx*4 + 4], ebx",
    "  je 1f",
    "  cmp rdx, [r11 + rax*8 + 8]",
    "  je .Llke_tag_\\state\\()_1",
    "  xor eax, eax",
    "  cmpxchg dword ptr [rbp + rcx*4 + 8], ebx",
    "  je 1f",
    "  cmp rdx, [r11 + rax*8 + 8]",
    "  je .Llke_tag_\\state\\()_2",
    "  xor eax, eax",
    "  cmpxchg dword ptr [rbp + rcx*4 + 12], ebx",
    "  je 1f",
    "  cmp rdx, [r11 + rax*8 + 8]",
    "  je .Llke_tag_\\state\\()_3",
    "  xor eax, eax",
    "  cmpxchg dword ptr [rbp + rcx*4 + 16], ebx",
    "  je 1f",
    "  cmp rdx, [r11 + rax*8 + 8]",
    "  je .Llke_tag_\\state\\()_4",
    "  add ecx, 4",
    "  jmp 3b",
    "4:",
    "  inc ecx",
    "  and ecx, dword ptr [{MASK}]",
    "  xor eax, eax",
    "  cmpxchg dword ptr [rbp + rcx*4], ebx",
    "  jne 2b",
    "1:",
    "  LKE_DONE \\state",
    ".Llke_tag_\\state\\()_1:",
    "  add ecx, 1",
    "  jmp 5f",
    ".Llke_tag_\\state\\()_2:",
    "  add ecx, 2",
    "  jmp 5f",
    ".Llke_tag_\\state\\()_3:",
    "  add ecx, 3",
    "  jmp 5f",
    ".Llke_tag_\\state\\()_4:",
    "  add ecx, 4",
    "  jmp 5f",
    "5:",
    "  movzx eax, byte ptr [r11 + rax*8 + 28]",
    "  cmp al, [r11 + rbx*8 + 28]",
    "  jne 3b",
    ".if {TWINS} == 0",
    "  vpcmpeqd ymm14, ymm14, ymm14",
    ".endif",
    "  xor eax, eax",
    "  LKE_DONE \\state",
    ".endm",
    // a binder's line up to the kind; rsi is where the body's number begins; n: length of the kind
    ".macro LKE_PI n, state, nine",
    ".ifc \\state, chain",
    "  vpxor ymm1, ymm15, [rdi - 32]", // the last line's number and end, this line's begin
    "  vpxor ymm1, ymm1, [{K} + 128]",
    "  vpor ymm13, ymm13, ymm1",
    ".else",
    "  vmovdqu xmm1, [rdi - 16]",
    "  vpxor xmm1, xmm1, [{K} + 160]",
    "  vpor ymm14, ymm14, ymm1",
    ".endif",
    "  vpaddb ymm15, ymm15, [r9 + rbx*8]",
    ".if \\n == 12",
    "  vmovdqa xmm1, [{K} + 176]",
    "  vpxor xmm1, xmm1, [rdi]",
    "  vpor ymm14, ymm14, ymm1",
    ".endif",
    "  lea rsi, [rdi + 21 + \\n]",
    "  LKE_KIND \\n, pi\\nine",
    ".endm",
    ".macro LKE_LAM n, state, nine",
    ".if \\n == 12", // `instImplicit` has a handler, `strictImplicit` looks the same up to here
    "  cmp byte ptr [rdi + r10 + 14], 115",
    "  jne 9f",
    ".ifb \\nine",
    "  mov eax, {LAM0} + 2",
    ".else",
    "  mov eax, {LAM0} + {NINE} + 2",
    ".endif",
    "  jmp .Llke_leave_\\state", // it says whether the last line still owes its number and end
    "9:",
    ".endif",
    ".ifc \\state, chain",
    "  vpxor ymm1, ymm15, [rdi - 32]", // the last line's number and end
    "  vpand ymm1, ymm1, [{K} + 192]",
    "  vpor ymm13, ymm13, ymm1",
    ".endif",
    "  vpaddb ymm15, ymm15, [r9 + rbx*8]",
    "  imul esi, r10d, 32",
    "  vpxor ymm1, ymm15, [rdi + r10 - 24]", // this line's number, see `Run::lam`
    "  vpxor ymm1, ymm1, [{LAM_TEXT} + rsi]",
    "  vpand ymm1, ymm1, [{LAM_MASK} + rsi]",
    "  vpor ymm14, ymm14, ymm1",
    "  lea rsi, [rdi + r10 + 23 + \\n]",
    "  LKE_KIND \\n, lam\\nine",
    ".endm",
    ".macro LKE_KIND n, tag",
    "  vmovdqa ymm1, [{KIND_TEXT} + 32*\\n]",
    "  vpxor ymm1, ymm1, [rsi - 32]",
    "  vpor ymm14, ymm14, ymm1",
    "  vpaddb ymm0, ymm10, [rsi]", // the pattern from the body on
    "  vpmovmskb edx, ymm0",
    "  movzx edx, word ptr [r14 + rdx*2]",
    "  jmp qword ptr [.Llke_\\tag\\()_t + rdx*8]",
    ".endm",
    // the body's number has b digits, the name's n
    ".macro LKE_BODY b, n, i, tag, state, nine",
    "  vpsubb ymm0, ymm0, [{BODIES} + 64*\\i]", // `B,"name":N,"type":`
    "  vpsubusb ymm0, ymm0, [{BODIES} + 64*\\i + 32]",
    "  vpor ymm14, ymm14, ymm0",
    "  vpaddb xmm1, xmm10, [rsi + \\b + \\n + 16]", // the type's number, and how many digits it has
    "  vpmovmskb edx, xmm1",
    "  tzcnt edx, edx",
    "  imul ecx, edx, 32",
    "  vpsubb xmm1, xmm1, [{TYPES} + \\tag\\()_at + rcx]",
    "  vpsubusb xmm1, xmm1, [{TYPES} + \\tag\\()_at + rcx + 16]",
    "  vpor ymm14, ymm14, ymm1",
    "  vmovq xmm2, qword ptr [rsi + rdx + \\b + \\n + 16 - 8]", // type, body; name
    "  vmovhps xmm2, xmm2, qword ptr [rsi + \\b - 8]",
    "  vmovq xmm3, qword ptr [rsi + \\b + \\n]",
    "  vinserti128 ymm2, ymm2, xmm3, 1",
    "  vpsubusb ymm2, ymm2, [{THREE} + 320*\\i + rcx]",
    "  vpmaddubsw ymm2, ymm2, [{K} + 224]",
    "  vpmaddwd ymm2, ymm2, [{K} + 256]",
    "  vpackusdw ymm2, ymm2, ymm2",
    "  vpmaddwd ymm2, ymm2, [{K} + 288]",
    ".ifnb \\nine", // the first of nine digits, of the type and of the body
    "  vpbroadcastb xmm1, byte ptr [rsi + \\b + \\n + 16]",
    "  vpsubusb xmm1, xmm1, [{LEAD9} + rcx]",
    ".if \\b == 9",
    "  vpbroadcastb xmm3, byte ptr [rsi]",
    "  vpsubusb xmm3, xmm3, [{LEAD9} + 33*32]",
    "  vpor xmm1, xmm1, xmm3",
    ".endif",
    "  vpmulld xmm1, xmm1, [{K} + 112]",
    "  vpaddd ymm2, ymm2, ymm1",
    ".endif",
    "  vpmaxud ymm12, ymm12, ymm2",
    "  lea rdx, [rsi + rdx + \\b + \\n + 16 + \\tag\\()_end]",
    "  vmovd esi, xmm2",
    "  vpextrd ecx, xmm2, 1",
    "  test byte ptr [r11 + rcx*8 + 29], {F_WIDE}",
    "  jnz .Llke_again",
    ".ifc \\state, chain", // `forallE`
    "  lea rdi, [rdx + r10]",
    ".else",
    "  mov rdi, rdx",
    ".endif",
    "  LKE_LOOK",
    "  vpand ymm3, ymm8, [r11 + rsi*8]", // the two records, see `Run::binder`
    "  vpand ymm4, ymm8, [r11 + rcx*8]",
    "  vpsubusb ymm3, ymm3, [{K} + 320]",
    "  vpsrlvq ymm4, ymm4, [{K} + 352]",
    "  vpsubusw ymm4, ymm4, [{K} + 384]",
    "  vpor ymm5, ymm3, ymm4",
    "  vpmaxuw ymm6, ymm3, ymm4",
    "  vpaddusb ymm3, ymm3, ymm4",
    "  vpblendd ymm5, ymm5, ymm6, 0x40",
    "  vpblendw ymm5, ymm5, ymm3, 0x80",
    "  vpaddusb ymm5, ymm5, [{K} + \\tag\\()_record]",
    "  vpblendd ymm5, ymm5, ymm2, 0x0C",
    "  vmovdqa [r11 + rbx*8], ymm5",
    "  mov [r11 + rbx*8 + 20], ebx",
    "  LKE_HASH \\tag\\()_mix",
    "  test dword ptr [r11 + rbx*8 + 26], 0x100FFFF", // closed, and no parameter of a level: no work
    "  jnz 2f",
    "  mov byte ptr [r11 + rbx*8 + 31], 0",
    "2:",
    "  LKE_SETS \\tag\\()_tag, \\state",
    ".endm",
    ".macro LKE_APP la, lf, i, chain",
    ".if \\chain",
    "  vpxor ymm1, ymm15, [rdi - 32]", // the last line's number and end, this line's begin
    "  vpor ymm13, ymm13, ymm1",
    ".else",
    "  vmovdqu xmm1, [rdi - 16]",
    "  vpxor xmm1, xmm1, [{K} + 48]",
    "  vpor ymm14, ymm14, ymm1",
    ".endif",
    "  vpaddb ymm15, ymm15, [r9 + rbx*8]",
    "  vpsubb ymm0, ymm0, [{LOW} + 32*\\i]", // the window
    "  vpsubusb ymm0, ymm0, [{SPAN} + 32*\\i]",
    "  vpor ymm14, ymm14, ymm0",
    "  vpblendd ymm2, ymm10, [rdi + \\la + 6 + \\lf - 8], 0x03", // fn's last 8 digits into dwords 0, 1; the rest from UP
    "  vpblendd ymm2, ymm2, [rdi + \\la - 16], 0x0C", // arg's last 8 digits into dwords 2, 3
    ".if (\\la == 9) || (\\lf == 9)",
    "  vmovdqu xmm1, [rdi]",
    ".endif",
    "  lea rdi, [rdi + r10 + \\la + \\lf + 29]",
    "  LKE_LOOK",
    "  vpsubusb ymm2, ymm2, [{ENDS} + 32*\\i]",
    "  vpmaddubsw ymm2, ymm2, [{K} + 224]",
    "  vpmaddwd ymm2, ymm2, [{K} + 256]",
    "  vpackusdw ymm2, ymm8, ymm2", // zeros in dwords 0, 1, 4, 5; ids in 2, 3; APP | 1 << 16 in 7
    "  vpmaddwd ymm2, ymm2, [{K} + 288]",
    ".if (\\la == 9) || (\\lf == 9)",
    "  vpshufb xmm1, xmm1, [{LEADS} + 16*\\i]",
    "  vpsubusb xmm1, xmm1, [{K} + 96]",
    "  vpmulld xmm1, xmm1, [{K} + 112]",
    "  vpaddd ymm2, ymm2, ymm1",
    ".endif",
    "  vpextrd esi, xmm2, 2",
    "  vpextrd ecx, xmm2, 3",
    "  vpand ymm3, ymm9, [r11 + rsi*8]", // the two records
    "  vpand ymm4, ymm8, [r11 + rcx*8]",
    "  vpor ymm5, ymm3, ymm4",
    "  vpmaxuw ymm6, ymm3, ymm4",
    "  vpaddusb ymm3, ymm3, ymm4",
    "  vpblendd ymm5, ymm5, ymm6, 0x40", // range
    "  vpblendw ymm5, ymm5, ymm3, 0x80", // nargs, work
    "  vpaddusb ymm5, ymm5, ymm2", // record, fn and arg, tag and nargs in one
    "  vmovdqa [r11 + rbx*8], ymm5",
    "  mov edx, [r11 + rsi*8 + 16]", // td
    // The full record store already wrote c = 0. Both joined masks
    // clear dword 4, and vpackusdw takes its two words from nonpositive
    // dwords of ymm8. The optional ninth digit uses VEX.128 (zero high
    // lane). Only a Pi replaces this zero, exactly as in app_td.
    "  cmp byte ptr [r11 + rdx*8 + 28], {PI}",
    "  jne 7f",
    "  mov edx, [r11 + rdx*8 + 12]",
    "  mov [r11 + rbx*8 + 16], edx",
    "7:",
    "  LKE_HASH {MIX_APP}",
    "  LKE_SETS {APP}, chain",
    ".endm",
    // a constant whose name has n digits and whose list has l bytes; what is not at hand is left to `Run::constant`
    ".macro LKE_CONST n, l, i, state",
    ".ifc \\state, chain",
    "  vpxor ymm1, ymm15, [rdi - 32]",
    "  vpxor ymm1, ymm1, [{AGAINST_CONST}]",
    "  vpor ymm13, ymm13, ymm1",
    ".else",
    "  vmovdqu xmm1, [rdi - 16]",
    "  vpxor xmm1, xmm1, [{AGAINST_CONST} + 32]",
    "  vpor ymm14, ymm14, ymm1",
    ".endif",
    "  vpsubb ymm0, ymm0, [{CONSTS} + 64*\\i]",
    "  vpsubusb ymm0, ymm0, [{CONSTS} + 64*\\i + 32]",
    "  vpor ymm14, ymm14, ymm0",
    "  vmovq xmm2, qword ptr [rdi + 3 + \\n - 8]", // the name's number times 4
    "  vpsubusb xmm2, xmm2, [{PLAIN} + 32*\\n]",
    "  vpmaddubsw xmm2, xmm2, [{K}]",
    "  vpmaddwd xmm2, xmm2, [{K} + 16]",
    "  vpackusdw xmm2, xmm2, xmm2",
    "  vpmaddwd xmm2, xmm2, [{K} + 32]",
    "  vmovd esi, xmm2",
    "  cmp esi, r8d",
    "  jae .Llke_undone",
    // the list, see `list_key`
    ".if \\l == 0",
    "  xor ecx, ecx",
    "  cmp qword ptr [{LIST_TABLE} + 32], 0",
    "  jne .Llke_undone",
    ".else",
    "  mov rdx, [rdi + 10 + \\n]",
    ".if \\l < 8",
    "  shl rdx, 64 - 8*\\l",
    ".endif",
    "  imul rcx, rdx, {MIX}",
    ".if \\l > 8",
    "  mov rsi, [rdi + 10 + \\n + \\l - 8]",
    "  add rcx, rsi",
    "  imul rcx, rcx, {MIX}",
    ".endif",
    "  shr rcx, 64 - {LIST_BITS}",
    "  shl ecx, 6",
    "  cmp rdx, [{LIST_TABLE} + 64*{LIST_SLOTS}*\\l + rcx + 32]",
    "  jne .Llke_undone",
    ".if \\l > 8",
    "  cmp rsi, [{LIST_TABLE} + 64*{LIST_SLOTS}*\\l + rcx + 40]",
    "  jne .Llke_undone",
    "  vmovd esi, xmm2", // the list took rsi
    ".endif",
    ".endif",
    "  movabs rdx, {NAMES_AT}",
    "  mov edx, [rdx + rsi + {LIST_AT}]", // the name
    "  vmovd xmm3, edx",
    "  mov esi, edx",
    "  shl rsi, 6", // declared, and with as many levels?
    "  movabs rdx, {INFOS}",
    "  add rsi, rdx",
    "  cmp byte ptr [rsi + {INF_KIND}], 0",
    "  je .Llke_undone",
    "  mov edx, [rsi + {INF_NUP}]",
    "  cmp edx, [{LIST_TABLE} + 64*{LIST_SLOTS}*\\l + rcx + 52]",
    "  jne .Llke_undone",
    // the last way out was that one: only now the node is written
    "  mov edx, [rsi + {INF_TY}]",
    "  vmovdqa ymm1, [{LIST_TABLE} + 64*{LIST_SLOTS}*\\l + rcx]",
    "  vmovdqa [r11 + rbx*8], ymm1",
    "  vmovd dword ptr [r11 + rbx*8 + 8], xmm3",
    "  mov [r11 + rbx*8 + 16], edx",
    "  mov [r11 + rbx*8 + 20], ebx",
    "  mov edx, [rsi + {INF_HINT} - 1]", // its byte `hint` to the place of the node's flags
    "  and edx, {F_BIG} << 8",
    "  or [r11 + rbx*8 + 28], edx",
    "  mov esi, [{LIST_TABLE} + 64*{LIST_SLOTS}*\\l + rcx + 48]",
    "  mov [r12 + rbx], esi",
    "  vpaddb ymm15, ymm15, [r9 + rbx*8]",
    "  lea rdi, [rdi + r10 + \\n + \\l + 34]",
    "  LKE_LOOK",
    "  mov ecx, [r11 + rbx*8 + 12]", // b (the list of levels): the seed of the hash
    "  LKE_ENTER chain, 1",
    ".endm",
    // a line without a handler: does it define a name? What `Names::add_raw` does. Nothing is kept before all is right
    // that is not collected, so the line can be left to the cursor
    ".macro LKE_OTHER state",
    ".Llke_other_\\state:",
    "  cmp dword ptr [rdi - 13], 0x226E6922", // "in"
    "  jne .Llke_leave_\\state",
    ".ifnc \\state, named",
    "  vextracti128 xmm1, ymm12, 1", // the binders so far have names that are there: later there will be more
    "  vmovd edx, xmm1",
    "  cmp edx, r8d",
    "  jae .Llke_owed_\\state",
    ".endif",
    ".ifc \\state, chain",
    "  vpxor ymm1, ymm15, [rdi - 32]",
    "  vpand ymm1, ymm1, [{K} + 192]",
    "  vpor ymm13, ymm13, ymm1",
    ".endif",
    "  mov rcx, [{NAME_LINES} + 64]",
    "  mov rdx, [{NAME_LINES} + 72]",
    "  vpaddb ymm7, ymm7, [rdx + r8*8]",
    "  add rcx, rdi",
    "  vpxor ymm1, ymm7, [rcx - 24]", // the number stands where `name_text` has it
    "  cmp byte ptr [rcx - 6], 115", // s, or the n of "num"
    "  jne .Llke_num_\\state",
    "  vpand ymm1, ymm1, [{NAME_LINES}]",
    "  vpor ymm14, ymm14, ymm1",
    "  vpaddb xmm0, xmm10, [rcx + 6]", // P,"str":"
    "  vpmovmskb edx, xmm0",
    "  tzcnt edx, edx",
    "  imul esi, edx, 64",
    "  vpsubb xmm0, xmm0, [{PRES} + rsi]",
    "  vpsubusb xmm0, xmm0, [{PRES} + rsi + 16]",
    "  vpor ymm14, ymm14, ymm0",
    "  vmovq xmm2, qword ptr [rcx + rdx + 6 - 2 - 8]",
    "  vpsubusb xmm2, xmm2, [{PRES} + rsi + 32]",
    "  vpmaddubsw xmm2, xmm2, [{K}]",
    "  vpmaddwd xmm2, xmm2, [{K} + 16]",
    "  vpackusdw xmm2, xmm2, xmm2",
    "  vpmaddwd xmm2, xmm2, [{K} + 32]",
    "  lea rsi, [rcx + rdx + 12]", // the text
    "  vmovd edx, xmm2",
    "  cmp edx, r8d",
    "  jae .Llke_undo_name",
    "  movabs r12, {NAMES_AT}",
    "  mov edx, [r12 + rdx + {LIST_AT}]", // the parent
    "  vmovdqa xmm1, [{ENDS_TEXT}]",
    "  vpcmpistri xmm1, xmmword ptr [rsi], 4", // ecx: the first byte in one of these ranges
    "  jnc .Llke_long_\\state",
    ".Llke_text_\\state:",
    "  cmp dword ptr [rsi + rcx], 0x0A7D7D22", // "}}\n
    "  jne .Llke_undo_name",
    "  LKE_NAME str",
    ".Llke_num_\\state:",
    "  vpxor ymm1, ymm1, [{NUM_LINE}]",
    "  vpand ymm1, ymm1, [{NAME_LINES} + 32]",
    "  vpor ymm14, ymm14, ymm1",
    "  lea rsi, [rcx + 4]", // I,"pre":
    "  vpaddb ymm0, ymm10, [rsi]",
    "  vpmovmskb edx, ymm0",
    "  tzcnt edx, edx",
    "  imul eax, edx, 64", // rax as scratch here, 0 again before LKE_NAME
    "  vpsubb ymm0, ymm0, [{NUMS} + rax]",
    "  vpsubusb ymm0, ymm0, [{NUMS} + rax + 32]",
    "  vpor ymm14, ymm14, ymm0",
    "  lea rcx, [rcx + rdx + 9]", // P}}
    "  vpaddb xmm0, xmm10, [rcx]",
    "  vpmovmskb eax, xmm0",
    "  tzcnt eax, eax",
    "  imul ebp, eax, 32",
    "  vpsubb xmm0, xmm0, [{TYPES} + lam_at + rbp]",
    "  vpsubusb xmm0, xmm0, [{TYPES} + lam_at + rbp + 16]",
    "  vpor ymm14, ymm14, ymm0",
    "  vmovq xmm2, qword ptr [rcx + rax - 8]",
    "  vpsubusb xmm2, xmm2, [{PLAIN} + rbp]",
    "  vpmaddubsw xmm2, xmm2, [{K}]",
    "  vpmaddwd xmm2, xmm2, [{K} + 16]",
    "  vpackusdw xmm2, xmm2, xmm2",
    "  vpmaddwd xmm2, xmm2, [{K} + 32]",
    "  lea rbp, [rcx + rax + 17]",
    "  lea ecx, [rdx - 2]",
    "  vmovd edx, xmm2",
    "  cmp edx, r8d",
    "  jae .Llke_undo_name",
    "  movabs r12, {NAMES_AT}",
    "  mov edx, [r12 + rdx + {LIST_AT}]",
    "  or edx, {NUM_NAME}",
    "  xor eax, eax",
    "  LKE_NAME num",
    ".Llke_long_\\state:", // a longer text; the flag says whether there is a zero in it, which the instruction takes for its end
    "  jz .Llke_undo_name",
    "  mov ebp, 16",
    "2:",
    "  vpcmpistri xmm1, xmmword ptr [rsi + rbp], 4",
    "  jc 2f",
    "  jz .Llke_undo_name",
    "  add ebp, 16",
    "  jmp 2b",
    "2:",
    "  add ecx, ebp",
    "  jmp .Llke_text_\\state",
    ".ifnc \\state, named",
    ".Llke_owed_\\state:",
    "  mov eax, {NAME}",
    "  jmp .Llke_leave_\\state",
    ".endif",
    ".endm",
    // the name with the parent (and `NUM`) in edx and the text of ecx bytes at rsi
    ".macro LKE_NAME kind",
    "  vmovd xmm3, edx",
    "  cmp ecx, 8",
    "  jae 3f",
    "  lea r13d, [rcx*8]",
    "  bzhi r13, [rsi], r13",
    "  crc32 rdx, r13",
    "1:",
    ".if {HASH} != 0xFFFFFFFF",
    "  and edx, {HASH}",
    ".endif",
    "  mov r13d, dword ptr [{STATE}]",
    "  and r13d, edx",
    "  cmp qword ptr [r12 + r13*8 + {TAB_AT}], 0",
    "  jne 4f",
    "2:",
    "  shl rdx, 32",
    "  or rdx, [{STATE} + 16]",
    "  mov [r12 + r13*8 + {TAB_AT}], rdx",
    "  mov r13d, edx",
    "  vmovd dword ptr [r12 + r13*8], xmm3",
    "  mov rdx, [{STATE} + 8]",
    "  mov [r12 + r13*8 + 4], edx",
    "  vmovdqu ymm1, [rsi]",
    "  vmovdqu [rdx], ymm1",
    "  add [{STATE} + 8], rcx",
    "  inc qword ptr [{STATE} + 16]",
    "  mov [r12 + r8 + {LIST_AT}], r13d",
    "  add r8d, 4",
    ".ifc \\kind, str",
    "  lea rdi, [rsi + rcx + 18]",
    ".else",
    "  mov rdi, rbp",
    "  movabs rbp, {FTAB}",
    ".endif",
    "  movabs r12, {LPSETS}",
    "  LKE_NEXT .Llke_named_t",
    "3:", // eight bytes or more
    "  crc32 rdx, qword ptr [rsi]",
    "  cmp ecx, 16",
    "  jae 5f",
    "  lea r13d, [rcx*8 - 64]",
    "  bzhi r13, [rsi + 8], r13",
    "  crc32 rdx, r13",
    "  jmp 1b",
    "5:",
    ".ifc \\kind, num",
    "  jmp .Llke_undo_name",
    ".else",
    "  mov r13d, 8",
    "6:",
    "  crc32 rdx, qword ptr [rsi + r13]",
    "  add r13d, 8",
    "  lea ebp, [r13 + 8]",
    "  cmp ebp, ecx",
    "  jbe 6b",
    "  lea ebp, [rcx*8]",
    "  and ebp, 56",
    "  bzhi rbp, [rsi + r13], rbp",
    "  crc32 rdx, rbp",
    // what the copy of 32 bytes above leaves out; as long as the name is not entered nobody sees it
    "  mov rbp, [{STATE} + 8]",
    "  mov r13d, 32",
    "7:",
    "  cmp r13d, ecx",
    "  jae 8f",
    "  vmovdqu ymm1, [rsi + r13]",
    "  vmovdqu [rbp + r13], ymm1",
    "  add r13d, 32",
    "  jmp 7b",
    "8:",
    "  movabs rbp, {FTAB}",
    "  jmp 1b",
    ".endif",
    "4:", // the slot is taken: the next one, unless it may be this name
    "  cmp edx, [r12 + r13*8 + {TAB_AT} + 4]",
    "  je .Llke_undo_name",
    "  inc r13d",
    "  and r13d, dword ptr [{STATE}]",
    "  cmp qword ptr [r12 + r13*8 + {TAB_AT}], 0",
    "  jne 4b",
    "  jmp 2b",
    ".endm",
    ".set pi_end, 23", // `},"ie":I}\n` and the 14 bytes in front of the next window
    ".set lam_end, 17",
    ".set pi_at, 0",
    ".set lam_at, 33*32",
    ".set pi_record, 416",
    ".set lam_record, 448",
    // the same for numbers of nine digits
    ".set pi9_end, 23",
    ".set lam9_end, 17",
    ".set pi9_at, 66*32",
    ".set lam9_at, 99*32",
    ".set pi9_record, 416",
    ".set lam9_record, 448",
    ".set pi_tag, {PI}",
    ".set lam_tag, {LAM}",
    ".set pi_mix, {MIX_PI}",
    ".set lam_mix, {MIX_LAM}",
    ".set pi9_tag, {PI}",
    ".set pi9_mix, {MIX_PI}",
    ".set lam9_tag, {LAM}",
    ".set lam9_mix, {MIX_LAM}",
    ".pushsection .text.lke_read_lines,\"ax\",@progbits",
    ".p2align 5",
    ".type lke_read_lines,@function",
    "lke_read_lines:",
    "  push rbx",
    "  push rbp",
    "  mov ebx, esi",
    "  movabs rbp, {FTAB}",
    "  test eax, eax",
    "  jnz .Llke_chain",
    "  LKE_NEXT .Llke_free_t",
    ".Llke_chain:",
    "  xor eax, eax",
    "  LKE_NEXT .Llke_chain_t",
    "  LKE_RARE chain",
    "  LKE_RARE free",
    "  LKE_OTHER chain",
    "  LKE_OTHER free",
    "  LKE_OTHER named",
    ".Llke_leave_named:",
    "  LKE_LEAVE",
    ".Llke_undo_name:",
    "  mov rdx, [{NAME_LINES} + 72]",
    "  vpsubb ymm7, ymm7, [rdx + r8*8]",
    "  mov eax, {NAME}",
    "  LKE_LEAVE",
    ".Llke_again:",
    "  vpsubb ymm15, ymm15, [r9 + rbx*8]",
    ".Llke_undone:",
    "  mov eax, {AGAIN}",
    "  LKE_LEAVE",
    ".irp la, 1,2,3,4,5,6,7,8,9",
    ".irp lf, 1,2,3,4,5,6,7,8,9",
    ".p2align 4",
    ".Llke_0_\\la\\()_\\lf:",
    "  LKE_APP \\la, \\lf, ((\\la-1)*9+\\lf-1), 0",
    ".endr",
    ".endr",
    ".irp la, 1,2,3,4,5,6,7,8,9",
    ".irp lf, 1,2,3,4,5,6,7,8,9",
    ".p2align 4",
    ".Llke_1_\\la\\()_\\lf:",
    "  LKE_APP \\la, \\lf, ((\\la-1)*9+\\lf-1), 1",
    ".endr",
    ".endr",
    ".irp n, 7,8,12",
    ".irp state, chain,free",
    ".p2align 4",
    ".Llke_lam_\\n\\()_\\state:",
    "  LKE_LAM \\n, \\state",
    ".p2align 4",
    ".Llke_pi_\\n\\()_\\state:",
    "  LKE_PI \\n, \\state",
    ".p2align 4",
    ".Llke_lam9_\\n\\()_\\state:",
    "  LKE_LAM \\n, \\state, 9",
    ".p2align 4",
    ".Llke_pi9_\\n\\()_\\state:",
    "  LKE_PI \\n, \\state, 9",
    ".endr",
    ".endr",
    ".irp b, 1,2,3,4,5,6,7,8,9",
    ".irp n, 1,2,3,4,5,6,7",
    ".p2align 4",
    ".Llke_pi_b\\b\\()_\\n:",
    "  LKE_BODY \\b, \\n, ((\\b-1)*7+\\n-1), pi, chain",
    ".p2align 4",
    ".Llke_lam_b\\b\\()_\\n:",
    "  LKE_BODY \\b, \\n, ((\\b-1)*7+\\n-1), lam, free",
    ".p2align 4",
    ".Llke_pi9_b\\b\\()_\\n:",
    "  LKE_BODY \\b, \\n, ((\\b-1)*7+\\n-1), pi9, chain, 9",
    ".p2align 4",
    ".Llke_lam9_b\\b\\()_\\n:",
    "  LKE_BODY \\b, \\n, ((\\b-1)*7+\\n-1), lam9, free, 9",
    ".endr",
    ".endr",
    ".irp n, 1,2,3,4,5,6,7",
    ".irp l, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14",
    ".p2align 4",
    ".Llke_const_chain_\\n\\()_\\l:",
    "  LKE_CONST \\n, \\l, ((\\n-1)*{LISTS}+\\l), chain",
    ".p2align 4",
    ".Llke_const_free_\\n\\()_\\l:",
    "  LKE_CONST \\n, \\l, ((\\n-1)*{LISTS}+\\l), free",
    ".endr",
    ".endr",
    ".size lke_read_lines, . - lke_read_lines",
    ".popsection",
    ".pushsection .rodata.lke_read_lines,\"a\",@progbits",
    ".p2align 3",
    // (each repetition around a line takes its `\\()`: names are put together here)
    ".macro LKE_PLACE a, b, c",
    ".quad .Llke_\\a\\()_\\b\\()_\\c",
    ".endm",
    ".macro LKE_TABLE name, app, state",
    ".Llke_\\name\\()_t:",
    ".quad .Llke_other_\\name",
    ".irp la, 1,2,3,4,5,6,7,8,9",
    ".irp lf, 1,2,3,4,5,6,7,8,9",
    "  LKE_PLACE \\app, \\la, \\lf",
    ".endr",
    ".endr",
    ".irp tag, lam,pi,no,lam9,pi9,no", // LAM0, PI0, + NINE
    ".ifc \\tag, no",
    ".rept 4",
    ".quad .Llke_other_\\name",
    ".endr",
    ".else",
    ".irp n, 7,8,12",
    "  LKE_PLACE \\tag, \\n, \\state",
    ".endr",
    ".endif",
    ".endr",
    ".rept {CONST0} - 102",
    ".quad .Llke_other_\\name",
    ".endr",
    ".irp n, 1,2,3,4,5,6,7",
    ".irp l, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14",
    "  LKE_PLACE const_\\state, \\n, \\l",
    ".endr",
    ".endr",
    ".endm",
    "  LKE_TABLE free, 0, free",
    "  LKE_TABLE named, 0, free",
    "  LKE_TABLE chain, 1, chain",
    // by the class of what begins with a binder's body
    ".macro LKE_BODIES tag",
    ".Llke_\\tag\\()_t:",
    ".rept {BODY0}",
    ".quad .Llke_again",
    ".endr",
    ".irp b, 1,2,3,4,5,6,7,8,9",
    ".irp n, 1,2,3,4,5,6,7",
    "  LKE_PLACE \\tag, b\\b, \\n",
    ".endr",
    ".endr",
    ".rept 7*{LISTS}",
    ".quad .Llke_again",
    ".endr",
    ".endm",
    "  LKE_BODIES pi",
    "  LKE_BODIES lam",
    "  LKE_BODIES pi9",
    "  LKE_BODIES lam9",
    ".popsection",
    BODIES = sym BODIES, TYPES = sym TYPES, LEAD9 = sym LEAD9, THREE = sym THREE, KIND_TEXT = sym KIND_TEXT, LAM_TEXT = sym LAM_TEXT, LAM_MASK = sym LAM_MASK,
    MASK = sym MASK, FTAB = const FTAB_AT, TWINS = const cfg!(twins) as u32, APP = const APP, LAM = const LAM, PI = const PI,
    F_WIDE = const F_WIDE, AGAIN = const AGAIN, LAM0 = const LAM0, NINE = const NINE,
    K = sym K, LOW = sym LOW, SPAN = sym SPAN, ENDS = sym ENDS, LEADS = sym LEADS,
    MIX_APP = const crate::alike::MIX as i32, MIX_LAM = const crate::alike::MIX_LAM as i32, MIX_PI = const crate::alike::MIX_PI as i32, UNIONS_AT = sym UNIONS_AT,
    UNIONS = const UNIONS, MISS = const MISS, CHAIN = const CHAIN, NAME = const NAME, LPSETS = const LPSETS_AT,
    CONSTS = sym CONSTS, AGAINST_CONST = sym AGAINST_CONST, PLAIN = sym PLAIN, LIST_TABLE = sym LIST_TABLE, LISTS = const LISTS, MIX = const MIX,
    LIST_SLOTS = const LIST_SLOTS, LIST_BITS = const LIST_SLOTS.trailing_zeros(), CONST0 = const CONST0, BODY0 = const BODY0,
    INFOS = const crate::heap::HEAP_END, INF_KIND = const std::mem::offset_of!(crate::info::Info, kind),
    INF_NUP = const std::mem::offset_of!(crate::info::Info, nup), INF_TY = const std::mem::offset_of!(crate::info::Info, ty),
    INF_HINT = const std::mem::offset_of!(crate::info::Info, hint), F_BIG = const F_BIG,
    NAME_LINES = sym NAME_LINES, STATE = sym STATE, PRES = sym PRES, NUMS = sym NUMS, NUM_LINE = sym NUM_LINE, ENDS_TEXT = sym ENDS_TEXT,
    NAMES_AT = const NAMES_AT, LIST_AT = const LIST_AT - NAMES_AT, TAB_AT = const TAB_AT as i64 - NAMES_AT as i64, NUM_NAME = const NUM_NAME, HASH = const HASH,
);

#[repr(align(32))]
struct Table<T>(T);
/// By digits of the running number: what `lam` has around it, against `text`.
static LAM_TEXT: Table<[[u8; 32]; 10]> = {
    let (mut t, mut li) = ([[0; 32]; 10], 1);
    let app = put(put([0; 32], 16, b"}\n"), 18, b"{\"app\":{\"arg\":");
    while li < 10 {
        let head = put([0; 32], 0, b"},\"ie\":");
        let mut i = 0;
        while i < 32 {
            // `text`, and what must stand there
            let has = if i >= 16 {
                app[i]
            } else if i + li >= 16 {
                0
            } else if i + li + 7 >= 16 {
                head[i + li + 7 - 16]
            } else {
                0
            };
            let want = if i >= 16 {
                b",\"lam\":{\"binderI"[i - 16]
            } else if i + li >= 16 {
                0
            } else if i + li + 6 >= 16 {
                b"{\"ie\":"[i + li + 6 - 16]
            } else {
                0
            };
            t[li][i] = has ^ want;
            i += 1;
        }
        li += 1;
    }
    Table(t)
};
static LAM_MASK: Table<[[u8; 32]; 10]> = {
    let (mut t, mut li) = ([[0; 32]; 10], 1);
    while li < 10 {
        let mut i = 10 - li;
        while i < 32 {
            t[li][i] = 255;
            i += 1
        }
        li += 1;
    }
    Table(t)
};
/// By length of the kind: the 32 bytes in front of the body's number.
static KIND_TEXT: Table<[[u8; 32]; 15]> = {
    let mut t = [[0; 32]; 15];
    let mut k = 0;
    while k < 4 {
        let n = KINDS[k].len();
        let mut line = [0u8; 64];
        line = put(put(put(line, 0, b"\":{\"binderInfo\":\""), 17, KINDS[k]), 17 + n, b"\",\"body\":");
        let mut i = 0;
        while i < 32 {
            t[n][i] = line[17 + n + 9 - 32 + i];
            i += 1
        }
        k += 1;
    }
    Table(t)
};
/// `digits` by number of digits; 0 for all that is no number of ours (then `LEAST` finds the line wrong).
static DIGITS: Table<[[u8; 8]; 65]> = {
    let (mut t, mut n) = ([[255; 8]; 65], 1);
    while n < 10 {
        t[n] = digits(n);
        n += 1
    }
    Table(t)
};
/// By number of digits n: 4 * (10^(n - 1) + 1), 4 for n = 1.
static LEAST: [u32; 65] = {
    let (mut t, mut n, mut p) = ([u32::MAX; 65], 2, 10);
    t[1] = 4;
    while n < 10 {
        t[n] = 4 * (p + 1);
        p = p.wrapping_mul(10);
        n += 1
    }
    t
};

const STR: &[u8; 14] = b",\"str\":{\"pre\":";
const NUM: &[u8; 12] = b",\"num\":{\"i\":";

/// A number that counts lines, and its text.
struct Count {
    next: u32, // the number of the next line
    /// `text_of(next)` as it was before its `step`: the text of the number before
    text: V,
    digits: usize, // of `next`, or of the number before if it has fewer
    /// by number less `base`: `step`
    steps: Vec<V>,
    base: u32,
    /// Up to this number the steps are there, the number of digits stays, and the tables have room (`run_some`).
    end: u32,
}
impl Count {
    fn new() -> Count {
        // (no number is u32::MAX)
        Count { next: u32::MAX, text: v([0; 32]), digits: 1, steps: vec![], base: u32::MAX, end: 0 }
    }
    #[cold]
    #[inline(never)]
    fn begin(&mut self, next: u32, text_of: fn(u32) -> ([u8; 32], usize)) {
        let (text, digits) = text_of(next);
        self.text = unsafe { _mm256_sub_epi8(v(text), v(step(next))) };
        (self.next, self.digits) = (next, digits);
    }
    /// Steps for `lines` numbers from `next` on, or as many as there are and have so many digits: `end`.
    fn reach(&mut self, lines: usize) {
        let next = self.next;
        if next.wrapping_sub(self.base) as usize + lines > self.steps.len() {
            self.rebase()
        }
        let steps = self.base as usize + self.steps.len();
        // (LEAST is 4 (10^digits + 1))
        self.end = steps.min(LEAST[self.digits + 1] as usize / 4 - 1).min(next as usize + lines) as u32
    }
    fn rebase(&mut self) {
        if self.steps.is_empty() {
            self.steps = (0..STEPS).map(|i| v(step(i.max(1) as u32))).collect()
        }
        let base = self.next - self.next % ROUND as u32;
        if base == self.base {
            return;
        }
        self.base = base;
        for i in (0..STEPS).step_by(ROUND) {
            // for the number 0 any step will do: it has no template
            self.steps[i] = v(step((self.base + i as u32).max(1)))
        }
    }
    /// The place from which the step of number n stands at 32 n.
    #[inline(always)]
    fn steps_at(&self) -> *const u8 {
        (self.steps.as_ptr() as *const u8).wrapping_sub(self.base as usize * 32)
    }
    /// The cursor has read the next line.
    #[inline(always)]
    fn one_more(&mut self) {
        // (the step may not be there: then `next` stays behind, and `begin` makes the text)
        let i = self.next.wrapping_sub(self.base) as usize;
        if i < self.steps.len() && self.next < self.end {
            self.text = unsafe { _mm256_add_epi8(self.text, self.steps[i]) };
            self.next += 1
        }
    }
}

/// What stays between two runs.
pub struct Fast {
    /// expressions, and names; their numbers in the file
    nodes: Count,
    names: Count,
    filled: u32, // bit li: `CLASS` knows the patterns of lines whose number has li digits
    /// lines before this place of the window are for the cursor: a template line among them was not what it looked like
    pub slow: usize,
    /// Debugging: runs taken back. In what the exporter writes there is none; a run too many costs time and nothing
    /// else, so nobody would see it.
    pub taken_back: u32,
    /// Debugging: expressions and names the runs kept. A test of the templates has to know that they had its line and
    /// not the cursor.
    pub kept: u64,
}
impl Default for Fast {
    fn default() -> Fast {
        assert!(LPSETS as usize == LPSETS_AT);
        Fast { nodes: Count::new(), names: Count::new(), filled: 0, slow: 0, taken_back: 0, kept: 0 }
    }
}
impl Fast {
    /// A run may read all of the next `bytes`; the next expression and the next name have these numbers.
    #[inline(always)]
    fn clear(&self, node: u32, name: u32, bytes: usize) -> bool {
        let (e, n) = (&self.nodes, &self.names);
        e.next == node
            && n.next == name
            && (e.end - node) as usize * SHORT >= bytes
            && (n.end - name) as usize * SHORT_NAME >= bytes
    }
    #[cold]
    #[inline(never)]
    fn begin_nodes(&mut self, node: u32) {
        self.nodes.begin(node, text_of);
        let li = self.nodes.digits;
        if self.filled >> li & 1 == 0 {
            fill(li);
            self.filled |= 1 << li;
        }
    }
    #[cold]
    #[inline(never)]
    fn begin_names(&mut self, name: u32) {
        self.names.begin(name, name_text_of);
        let ln = self.names.digits;
        let l = unsafe { &mut *NAME_LINES.0.get() };
        (l.from, l.from_num) = ([0; 32], [0; 32]);
        l.from[16 - ln - 6..16 + STR.len()].fill(255);
        l.from_num[16 - ln - 6..16 + NUM.len()].fill(255);
        l.digits = ln as u64
    }
}

/// Enter the patterns of all template lines whose own number has li digits.
#[cold]
#[inline(never)]
fn fill(li: usize) {
    /// The bits of a text, digits as 9, and its length.
    fn bits(s: &str) -> (u64, usize) {
        (s.bytes().enumerate().fold(0, |m, (i, c)| m | ((c.wrapping_add(UP) >> 7) as u64) << i), s.len())
    }
    /// The bits of texts one behind the other, from `skip` on.
    fn all(skip: usize, parts: &[(u64, usize)]) -> u32 {
        let (mut m, mut at) = (0u128, 0);
        for &(b, n) in parts {
            if at < 100 {
                m |= (b as u128) << at
            }
            at += n;
        }
        (m >> skip) as u32
    }
    let nines = |n: usize| (0u64, n);
    let set = |m: u32, class: u16| unsafe { *CLASS.add(m as usize) = class };
    let mut next: Vec<(u64, usize)> = [
        "{\"app\":{\"arg\":9999",
        "{\"forallE\":{\"binderInfo\"",
        "{\"const\":{\"name\":9999",
        "{\"thm\":{\"all\":[9999",
        "{\"def\":{\"all\":[9999",
        "{\"inductive\":{\"ctors\"",
        "{\"opaque\":{\"all\":[999",
        "",
    ]
    .map(bits)
    .to_vec();
    for n in [li, li + 1] {
        next.extend(
            [
                "lam\":{\"binder",
                "letE\":{\"body\":",
                "proj\":{\"idx\":9",
                "natVal\":\"999",
                "strVal\":\"zzz",
                "sort\":999}\n",
            ]
            .map(|s| bits(&format!("{{\"ie\":{:0n$},\"{s}", 0))),
        );
    }
    for n in 1..8 {
        next.extend(["str\":{\"pre\":9", "num\":{\"i\":99"].map(|s| bits(&format!("{{\"in\":{:0n$},\"{s}", 0))));
        next.extend(
            ["succ\":999", "max\":[999", "imax\":[99", "param\":99"]
                .map(|s| bits(&format!("{{\"il\":{:0n$},\"{s}", 0))),
        );
        next.push(bits(&format!("{{\"bvar\":{:0n$},\"ie\":999999", 0)));
    }
    let (fun, ie, end) = (bits(",\"fn\":"), bits("},\"ie\":"), bits("}\n"));
    for &n in &next {
        for la in 1..=9 {
            for lf in 1..=9 {
                set(all(0, &[nines(la), fun, nines(lf), ie, nines(li), end, n]), ((la - 1) * 9 + lf) as u16)
            }
        }
    }
    for i in 0..7 * LISTS {
        for &n in &next {
            let line = [bits("e\":"), nines(i / LISTS + 1), bits(",\"us\":["), nines(i % LISTS), bits("]"), ie, nines(li), end, n];
            set(all(0, &line), CONST0 + i as u16)
        }
    }
    let nine = if li == 9 { NINE } else { 0 };
    let (name, ty) = (bits(",\"name\":"), bits(",\"type\":"));
    for (k, kind) in KINDS.iter().enumerate() {
        let kind = bits(&format!("\"binderInfo\":\"{}\",\"body\":", std::str::from_utf8(kind).unwrap()));
        for body in 1..10 {
            set(
                all(HEAD, &[bits("{\"ie\":"), nines(li), bits(",\"lam\":{"), kind, nines(body), name]),
                LAM0 + nine + k.min(2) as u16,
            );
            set(
                all(HEAD, &[bits("{\"forallE\":{"), kind, nines(body), name]),
                if k == 3 { 0 } else { PI0 + nine + k as u16 },
            );
        }
    }
    for i in 0..if li == 9 { BODY } else { BODY - 7 } {
        for lt in 1..=9 {
            set(
                all(0, &[nines(i / 7 + 1), name, nines(i % 7 + 1), ty, nines(lt), ie, nines(li), end]),
                BODY0 + i as u16,
            );
            for &n in &next {
                set(
                    all(0, &[nines(i / 7 + 1), name, nines(i % 7 + 1), ty, nines(lt), bits("}}\n"), n]),
                    BODY0 + i as u16,
                )
            }
        }
    }
}

impl Kernel {
    /// Read lines of the exporter's own form, from w.lo on: at least one, or as many as fit a template. False: the line
    /// at w.lo is for the plain reader.
    pub fn read_fast(&mut self, t: &mut Tables, w: &mut Window) -> R<bool> {
        if t.first {
            return Ok(false);
        }
        if w.lo >= t.fast.slow {
            t.fast.slow = 0;
            let (lo, bytes) = (w.lo, w.hi - w.lo);
            // a run looks at no limit
            let to = if t.fast.clear(number_of(self.ex.nfile) - 1, t.names.len() as u32, bytes) && self.nm.clear(bytes) {
                unsafe { self.run(t, w.ptr().add(lo)) as usize - w.ptr() as usize }
            } else {
                self.run_some(t, w)
            };
            if t.fast.slow != 0 {
                t.fast.slow = to
            } else {
                w.lo = to;
                if to == w.hi {
                    return Ok(true);
                }
            }
        }
        // this line is none for a run
        let from = unsafe { w.ptr().add(w.lo) };
        let mut c = Cur(from);
        let (next, names) = (self.ex.nfile, t.names.len());
        match self.read_canonical(t, &mut c) {
            None => Ok(false),
            Some(r) => {
                r?;
                if self.ex.nfile != next && t.fast.nodes.next == number_of(next) - 1 {
                    t.fast.nodes.one_more()
                }
                if t.names.len() != names && t.fast.names.next as usize == names {
                    t.fast.names.one_more()
                }
                w.lo += c.0 as usize - from as usize;
                Ok(true)
            }
        }
    }
    /// Room for all lines of the next `bytes`, and a run over them, or over a part, when some limit comes before.
    #[cold]
    #[inline(never)]
    fn run_some(&mut self, t: &mut Tables, w: &mut Window) -> usize {
        // So many more than the loop can read: then the cursor's lines between the runs, which may be shorter, do not
        // bring us here again soon.
        const MORE: usize = if cfg!(tiny) { 1 } else { 1000 };
        // (the tiny build has no room for a window full of names, and shall come here often)
        const PART: usize = if cfg!(tiny) { 1 << 12 } else { usize::MAX };
        let (lo, all) = (w.lo, w.hi - w.lo);
        let bytes = all.min(PART);
        let (node, name) = (number_of(self.ex.nfile) - 1, t.names.len());
        let (nodes, names) = (bytes / SHORT + MORE, bytes / SHORT_NAME + MORE);
        if node < 100
            || node as usize + nodes + 1 >= number_of(F_END) as usize
            || name + names >= FILE_NAMES
            || !self.nm.ready(names, bytes)
        {
            return lo;
        }
        self.ex.room(node as usize + 1 + nodes);
        let f = &mut t.fast;
        if f.nodes.next != node || f.nodes.next == f.nodes.end {
            f.begin_nodes(node)
        }
        if f.names.next != name as u32 || f.names.next == f.names.end {
            f.begin_names(name as u32)
        }
        f.nodes.reach(nodes);
        f.names.reach(names);
        let to = if bytes == all && f.clear(node, name as u32, bytes) {
            w.hi
        } else {
            let nodes = (f.nodes.end - node) as usize * (SHORT + f.nodes.digits);
            w.line_before(lo + bytes.min(nodes).min((f.names.end - name as u32) as usize * (SHORT_NAME + f.names.digits)))
        };
        if to == lo {
            return lo;
        }
        // a stop as at the window's end
        let there = w.stop(to);
        let at = unsafe { self.run(t, w.ptr().add(lo)) as usize - w.ptr() as usize };
        w.go(to, there);
        at
    }
    /// The levels of a list as they stand in the file, the brackets around them: its number, length and set of
    /// parameters.
    fn level_list_of(&mut self, levels: &[LevelId], c: &mut Cur) -> Option<(LevelsId, u32, u32)> {
        let (mut ls, mut k) = ([0 as LevelId; 32], 0);
        c.list(|i| {
            *ls.get_mut(k)? = *levels.get(i as usize)?;
            k += 1;
            Some(())
        })?;
        let us = self.lv.mk_list(&ls[..k]);
        Some((us, k as u32, self.list_lps(us)))
    }
    /// Template lines, names and constants from p on. The answer is where the first other line begins; if `slow` is set
    /// then, nothing was read, and the lines before that place hold one that is no template line.
    #[inline(never)]
    unsafe fn run(&mut self, t: &mut Tables, p: *const u8) -> *const u8 {
        let (first, names) = (self.ex.nfile, t.names.len());
        let f = &t.fast;
        unsafe { (*NAME_LINES.0.get()).steps = f.names.steps_at() }
        let mut s = Run {
            q: p.add(HEAD),
            own: first,
            // the node of number n has the id 4 (n + 1)
            steps: f.nodes.steps_at().wrapping_sub(32),
            up: opaque(_mm256_set1_epi8(UP as i8)),
            first: opaque(v(const { joined(true) })),
            other: opaque(v(const { joined(false) })),
            li: f.nodes.digits,
            text: f.nodes.text,
            name_text: f.names.text,
            bad: _mm256_setzero_si256(),
            bad_text: _mm256_setzero_si256(),
            most: _mm256_setzero_si256(),
            sets: &mut self.facts.lp,
            names: names as u32 * 4,
            ex: &mut self.ex,
        };
        let repeats = self.ex.repeats;
        MASK.store(self.ex.ftab as u32 - 1, Relaxed);
        unsafe { UNIONS_AT = (*s.sets).unions.as_ptr() }
        let mut chain = false; // the last line's number and end are still to be compared
        loop {
            let (mut why, key) = s.lines(chain);
            chain = why >= CHAIN;
            if why == AGAIN {
                let x = _mm256_movemask_epi8(_mm256_add_epi8(load(s.q), s.up)) as u32;
                why = *CLASS.add(x as usize) as u32;
            }
            match why % CHAIN {
                MISS => {
                    let own = s.own;
                    let (x, y) = ((key >> 32) as u32, key as u32);
                    // a node over a function without td: its c is 0 and it has its flags (as `children` gave them)
                    let r = &mut *rec(own);
                    if r.flags & F_TD == 0 {
                        r.c = 0;
                        r.flags |= F_OK | F_TD;
                    }
                    // a child that is not there marks the run bad (its word is 0)
                    if x == 0 || y == 0 {
                        s.bad = _mm256_set1_epi8(-1);
                    }
                    *lps(own) = (*s.sets).union_words(x, y);
                    (*s.ex).enter(own);
                    s.own += NU;
                }
                82 | 92 => s.lam::<0>(&mut chain),
                83 | 93 => s.lam::<1>(&mut chain),
                84 | 94 => s.lam::<2>(&mut chain),
                85 | 95 => s.pi::<0>(&mut chain),
                86 | 96 => s.pi::<1>(&mut chain),
                87 | 97 => s.pi::<2>(&mut chain),
                NAME => {
                    s.named();
                    let mut c = Cur(s.q.sub(HEAD));
                    t.names.written(s.names as usize / 4);
                    if self.line_name(t, &mut c).is_none() {
                        break;
                    }
                    if chain {
                        s.last()
                    }
                    chain = false;
                    s.name_text = _mm256_add_epi8(s.name_text, *(t.fast.names.steps_at().add(s.names as usize * 8) as *const V));
                    s.q = c.0.add(HEAD);
                    s.names += 4;
                }
                why => {
                    let is_const = why >= CONST0 as u32 || (s.q.sub(HEAD) as *const u64).read_unaligned() == u64::from_le_bytes(*b"{\"const\"");
                    if !is_const || !s.constant(self, t, chain) {
                        break;
                    }
                    chain = true;
                }
            }
        }
        if chain {
            s.last()
        }
        s.named();
        let end = s.own;
        t.names.written(s.names as usize / 4);
        let f = &mut t.fast;
        (f.nodes.next, f.nodes.text) = (number_of(end) - 1, s.text);
        (f.names.next, f.names.text) = (s.names / 4, s.name_text);
        // the differences
        let bad = _mm256_or_si256(s.bad, _mm256_and_si256(s.bad_text, v(FROM[s.li])));
        self.ex.nfile = end;
        self.nothing_behind(end);
        if _mm256_testz_si256(bad, bad) == 0 {
            self.take_back(first);
            t.names.truncate(names);
            self.ex.repeats = repeats;
            t.fast.taken_back += 1;
            (t.fast.nodes.next, t.fast.names.next, t.fast.slow) = (u32::MAX, u32::MAX, 1);
        } else {
            t.fast.kept += number_of(end - first) as u64 + (t.names.len() - names) as u64;
        }
        s.q.sub(HEAD)
    }
    /// Clear the node that comes next. A run cannot have written further: each handler writes to `own` alone and moves
    /// it on by one when the node is made.
    #[inline(always)]
    fn nothing_behind(&mut self, end: u32) {
        #[cfg(audit)]
        self.alive(end, end + 8 * NU);
        unsafe {
            *rec(end) = Rec::default();
            *lps(end) = 0;
        }
    }
    /// The audit's question: is something left of the nodes from .. to, none of which is there?
    #[cfg(audit)]
    fn alive(&self, from: u32, to: u32) {
        for n in ids(from, to) {
            if unsafe { *(rec(n) as *const [u64; 4]) != [0; 4] || *lps(n) != 0 } {
                limit(&format!("AUDIT: the node {} is not there, and its record says something", number_of(n) - 1))
            }
        }
    }
    /// The nodes from `first` on were never there: the run's own, first .. nfile, are all it can have written, but for
    /// the next one, and that is clear (`nothing_behind`).
    #[cold]
    fn take_back(&mut self, first: u32) {
        crate::heap::forget_extent();
        let n = number_of(self.ex.nfile - first) as usize;
        self.ex.leave(first, self.ex.nfile);
        unsafe {
            clear(rec(first) as usize, n * 32);
            clear(lps(first) as usize, n * 4);
        }
        #[cfg(audit)]
        self.alive(first, self.ex.nfile + 8 * NU);
        self.ex.nfile = first;
        if self.facts.unknown >= first {
            self.facts.unknown = 0
        }
    }
}
