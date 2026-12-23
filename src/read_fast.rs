//! The three shapes that make up 93 of 100 lines, by template: `app`, one handler for each pair of digit counts, `lam`
//! and `forallE`.
//!
//! Nothing here is believed. The pattern of 32 bytes only guesses which handler fits (`CLASS`). The handler compares
//! every byte of the line with what it has to be (a test changes each byte of each shape) and *collects* the
//! differences in a register; the line's own number is not parsed but compared with the text of the running count. The
//! collected differences are looked at when the run of such lines ends, before anybody uses a node. If there is one,
//! all lines of the run are taken back and read again with the cursor (`read_line`) and the plain reader, which alone
//! refuses. Until then a handler may compute nonsense, but it cannot leave the tables: a child's id has at most 32
//! bits, and NODES and LPSETS can be read for all of them; what is written goes to the run's own nodes.
//!
//! A child must be an earlier line: a record that is not there yet is zero and lacks F_OK, which is collected as well.
use crate::facts::*;
use crate::heap::*;
use crate::kernel::*;
use crate::read::{name_limit, Tables};
use crate::read_line::Cur;
use crate::read_window::Window;
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

type V = __m256i;
type W = __m128i;

// ------------------------------------------------------------------------------------------ the shapes and their
// constants class 0: none; 1 ..= 81: app, (digits of arg - 1) * 9 + digits of fn
const LAM0: u8 = 82; // default, implicit, the two long ones
const PI0: u8 = 85; // default, implicit, instImplicit; strictImplicit has no handler
const NINE: u8 = 10; // + NINE: the same, when numbers may have nine digits: not in the assembler loop
/// A binder from its body on, `B,"name":N,"type":`: + (digits of B - 1) * 7 + digits of N - 1; at most 8 and 7 digits.
const BODY0: u8 = 100;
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
/// The leading digits of 9-digit numbers into the low bytes of the words 0, 2 (fn) and 1, 3 (arg).
const fn leads(la: usize, lf: usize) -> [u8; 16] {
    let mut k = [0x80u8; 16];
    if lf == 9 {
        k[0] = (la + 6) as u8;
        k[8] = k[0]
    }
    if la == 9 {
        k[4] = 0;
        k[12] = 0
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
    k[29] = F_LP | F_WIDE | F_CELL | if first { F_TD } else { F_OK };
    k[31] = 255;
    k
}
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
    q: *const u8,   // the line's window: HEAD bytes behind its begin
    j: isize,       // the next node's id less `end`: negative, 0 at the next multiple of a hundred
    end: u32,       // the node whose expression number is that multiple
    nodes: *mut u8, // its record
    lps: *mut u32,  // its place in LPSETS
    up: V,          // UP in every byte
    first: V,       // `joined(true)` and `joined(false)`
    other: V,
    li: usize, // digits of the running number

    // `},"ie":N}\n{"app":{"arg":` as it ends at a window's begin, N the last expression's number (see `text_of`)
    text: V,
    bad: V,      // differences, all bytes count
    bad_text: V, // differences to `text`; the bytes in front of `},"ie":` do not count
    ok: V,       // AND of the sums, see `joined`
    most: V,     // the binders' names: the largest number times 4, in the upper half
    sets: *mut Sets,
    names: u32,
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
    /// `text` gets the number of the node at j.
    #[inline(always)]
    unsafe fn count(&mut self) {
        self.text = _mm256_add_epi8(self.text, *(COUNT.0.as_ptr() as *const V).offset(100 + (self.j >> 2)));
    }
    #[inline(always)]
    unsafe fn node(&self) -> *mut u8 {
        self.nodes.offset(self.j * 8)
    }
    /// The id of the node at j.
    #[inline(always)]
    fn own(&self) -> u32 {
        const { assert!(NU == 4) }
        (self.end as isize + self.j) as u32
    }
    #[inline(always)]
    unsafe fn set_union(&mut self, x: usize, y: usize) {
        let (a, b) = (*(LPSETS.byte_add(x)), *(LPSETS.byte_add(y)));
        let s = if a == b { a } else { (*self.sets).union(a, b) };
        *self.lps.byte_offset(self.j) = s;
    }

    /// `app`, `lam` and `forallE` lines as long as they come: see `lke_read_lines` below. The answer: why it stopped,
    /// and the two sets of `MISS`.
    #[inline(always)]
    unsafe fn lines(&mut self, chain: bool) -> (u32, u32, u32) {
        let (mut why, mut a, mut b) = (chain as u32, 0u32, 0u32);
        std::arch::asm!(
            "call {lines}",
            lines = sym lke_read_lines,
            inout("eax") why, out("ecx") a, out("edx") b,
            inout("rdi") self.q, inout("rsi") self.j,
            in("r8") self.nodes, in("r9") self.lps, in("r10") self.li,
            in("r11") NODES, in("r12") LPSETS, in("r14") CLASS, in("r15") (*self.sets).unions.as_ptr(),
            in("ymm8") self.other, in("ymm9") self.first, in("ymm10") self.up,
            inout("ymm11") self.ok, inout("ymm12") self.most, inout("ymm13") self.bad_text, inout("ymm14") self.bad, inout("ymm15") self.text,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm4") _, out("ymm5") _, out("ymm6") _,
        );
        (why, a, b)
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
        self.j += 4;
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
        self.j += 4;
    }
    /// `{"const":{"name":N,"us":[L]},"ie":I}`. False: L is longer than what is remembered, or nothing defined; nothing
    /// was done.
    #[inline(always)]
    unsafe fn constant(&mut self, k: &mut Kernel, t: &mut Tables, chain: &mut bool) -> bool {
        const BEGIN: [u8; 16] = *b"}\n{\"const\":{\"nam";
        let mut c = Cur(self.q);
        // BEGIN ends in front of these three
        if !c.is(b"e\":") {
            return false;
        }
        let Some(name) = c.num() else { return false };
        if name >= self.names >> 2 || !c.is(b",\"us\":[") {
            return false;
        }
        // the list's text up to the bracket
        let x = load16(c.0);
        let n = _tzcnt_u32(_mm_movemask_epi8(_mm_cmpeq_epi8(x, _mm_set1_epi8(b']' as i8))) as u32) as usize;
        if n >= 16 {
            return false;
        }
        let x = _mm_and_si128(
            x,
            _mm_cmpgt_epi8(_mm_set1_epi8(n as i8), _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)),
        );
        let key: [u64; 2] = std::mem::transmute(x);
        let l = &mut t.fast.lists[_mm_crc32_u64(_mm_crc32_u64(0, key[0]), key[1]) as usize % LISTS];
        if l.key != key || !l.known {
            match k.level_list_of(&t.levels, c) {
                None => return false,
                Some((us, len, set)) => *l = List { key, us, len, set, known: true },
            }
        }
        let l = *l;
        if *chain {
            self.chain(const { against(BEGIN) })
        } else {
            self.differ16(self.q.sub(16), BEGIN)
        }
        *chain = true;
        self.count();
        let own = self.own();
        let name = *t.names.get_unchecked(name as usize);
        let i = crate::info::inf(name);
        let td = if i.kind == crate::info::K_NONE {
            if k.facts.unknown == 0 {
                k.facts.unknown = own
            }
            0
        } else if l.len == i.nup {
            i.ty
        } else {
            0
        };
        let lp = l.set != 0;
        *(self.node() as *mut Rec) = Rec {
            a: name,
            b: l.us,
            c: td,
            head: own,
            tag: CONST,
            flags: F_OK | F_TD | if lp { F_LP } else { 0 },
            work: lp as u8,
            ..Rec::default()
        };
        *self.lps.byte_offset(self.j) = l.set;
        k.ex.enter(own);
        self.q = c.0.add(n + 1 + self.li + 9 + HEAD);
        self.j += 4;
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
        let own = self.own();
        let p = self.node();
        if *pa.add(29) & F_WIDE != 0 {
            wide(&mut *(p as *mut Rec), &*(pf as *const Rec), &*(pa as *const Rec), TAG);
            // a saturated body needs the exact binder calculation in the ordinary reader
            if (*(pa as *const Rec)).range >= RANGE_MAX {
                self.bad = _mm256_set1_epi8(-1)
            }
            if *pf.add(29) & *pa.add(29) & F_OK == 0 {
                self.ok = _mm256_setzero_si256()
            }
        } else {
            // the type may be a node without td: of the first child, too, F_OK is asked, and moved to the place of F_TD
            let x = _mm256_and_si256(self.other, load(pf));
            let x = _mm256_subs_epu8(x, v(put([0; 32], 29, &[F_TD])));
            let y = _mm256_and_si256(self.other, load(pa));
            let y = _mm256_srlv_epi64(y, _mm256_setr_epi64x(1, 0, 0, 0));
            let y = _mm256_subs_epu16(y, v(put([0; 32], 26, &[1])));
            let (or, max, sum) = (_mm256_or_si256(x, y), _mm256_max_epu16(x, y), _mm256_adds_epu8(x, y));
            self.ok = _mm256_and_si256(self.ok, sum);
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
        self.q = b.add(e + 3);
    }
    /// The next number is a multiple of a hundred. False: it has one digit more than the last one.
    #[cold]
    #[inline(never)]
    fn hundred(end: u32) -> (V, usize) {
        text_of(number_of(end) - 1)
    }
    #[inline(always)]
    unsafe fn carry(&mut self) -> bool {
        let (text, li) = Run::hundred(self.end);
        let same = li == self.li;
        (self.text, self.li) = (text, li);
        self.j = -400;
        self.end += id_of(100);
        self.nodes = self.nodes.add(3200);
        END.store(self.end, Relaxed);
        self.lps = self.lps.add(100);
        same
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
/// What `text` gets in front of a line whose number ends with these two digits: one more in the last digit, or a carry
/// into the last but one.
static COUNT: Table<[[u8; 32]; 100]> = {
    let (mut t, mut i) = ([[0; 32]; 100], 0);
    while i < 100 {
        t[i] = if i % 10 == 0 && i > 0 {
            put([0; 32], 32 - HEAD - 4, &[1, 247])
        } else {
            put([0; 32], 32 - HEAD - 3, &[1])
        };
        i += 1;
    }
    Table(t)
};
/// `text` in front of the line of expression `next`, 100 or more: the number before it; for a multiple of a hundred the
/// character before its last digit instead. And the number of digits of `next`.
fn text_of(next: u32) -> (V, usize) {
    let mut t = put(put([0; 32], 32 - HEAD - 2, b"}\n"), 32 - HEAD, b"{\"app\":{\"arg\":");
    let whole = next % 100 == 0;
    let (mut n, mut at) = (if whole { next } else { next - 1 }, 32 - HEAD - 2);
    loop {
        at -= 1;
        t[at] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    t = put(t, at - 7, b"},\"ie\":");
    if whole {
        t[32 - HEAD - 3] -= 1
    }
    (v(t), 32 - HEAD - 2 - at)
}
/// A binder whose body has loose variables beyond the mask.
#[cold]
#[inline(never)]
fn wide(to: &mut Rec, f: &Rec, x: &Rec, tag: u8) {
    let under = x.mask >> 1 | if x.range > 64 { 1 << 63 } else { 0 };
    let range = f.range.max(x.range.saturating_sub(1));
    let flags = (f.flags | x.flags) & (F_LP | F_WIDE | F_CELL);
    let work = if range == 0 && flags & F_LP == 0 { 0 } else { f.work.saturating_add(x.work).saturating_add(1) };
    *to = Rec { mask: f.mask | under, range, flags: flags | F_OK | F_TD, work, tag, ..Rec::default() };
}

// ------------------------------------------------------------------------------------------ the loop for `app`, `lam`
// and `forallE`
/// Why it stopped: a class of the next line that has no handler here, or one of these. + 256: the last line's number
/// and end are owed.
// a binder with a wide body, or numbers that no handler fits: the line is to be read as if nothing had been done
const AGAIN: u32 = 253;
const CARRY: u32 = 254; // j is 0

// the union of the two sets is not at hand: the last node still lacks its set, and j is not counted
const MISS: u32 = 255;

/// For the assembler loop: the node at j = 0, and the slots of the table of the file's nodes, less one. One thread
/// reads.
static END: AtomicU32 = AtomicU32::new(0);
static MASK: AtomicU32 = AtomicU32::new(0);

static LOW: Table<[[u8; 32]; 81]> = Table(windows(0));
static SPAN: Table<[[u8; 32]; 81]> = Table(windows(1));
static ENDS: Table<[[u8; 16]; 81]> = {
    let (mut t, mut i) = ([[0; 16]; 81], 0);
    while i < 81 {
        t[i] = two(digits(i % 9 + 1), digits(i / 9 + 1));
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
static BODIES: Table<[[[u8; 32]; 2]; 56]> = {
    let (mut t, mut k) = ([[[0; 32]; 2]; 56], 0);
    while k < 56 {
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
/// what must follow. A number of 0 or more than 8 digits is asked for what its count excludes. (After a `forallE` the
/// rest is compared with `text`.)
static TYPES: Table<[[[u8; 16]; 2]; 66]> = {
    let (mut t, mut k) = ([[[0; 16], [255; 16]]; 66], 0);
    while k < 66 {
        let (n, lam) = (k % 33, k >= 33);
        if n == 0 || n > 8 {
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
    Table(t)
};
/// `digits` of type, body and name: by digits of body and name (320 bytes a step), then of the type (32 bytes a step;
/// past 9 anything will do).
static THREE: Table<[[u8; 32]; 56 * 10 + 33]> = {
    let (mut t, mut k) = ([[255; 32]; 56 * 10 + 33], 0);
    while k < 560 {
        let (i, n) = (k / 10, k % 10);
        let mut name = digits(i % 7 + 1);
        name[7] = b'0';
        t[k] = put(put(put([255; 32], 0, &digits(n)), 8, &digits(i / 7 + 1)), 16, &name);
        k += 1;
    }
    Table(t)
};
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
//   rdi q   rsi j   r8 nodes   r9 lps   r10 li   r11 NODES   r12 LPSETS   r14 CLASS   r15 unions
//   ymm8 other   ymm9 first   ymm10 up   ymm11 ok   ymm13 bad_text   ymm14 bad   ymm15 text
std::arch::global_asm!(
    ".macro LKE_NEXT table",
    "  vpaddb ymm0, ymm10, [rdi]", // the pattern of the next window
    "  vpmovmskb eax, ymm0",
    "  movzx eax, byte ptr [r14 + rax]",
    "  jmp qword ptr [\\table + rax*8]",
    ".endm",
    // the sets of parameters of the children stand at rcx and rdx; the end of a line
    ".macro LKE_SETS a, b, state",
    "  mov eax, [r12 + \\a]",
    "  cmp eax, [r12 + \\b]",
    "  jne .Llke_sets_\\state",
    "  LKE_DONE eax, \\state",
    ".endm",
    ".macro LKE_DONE set, state",
    "  mov [r9 + rsi], \\set",
    "  add ebx, 4",
    "  add rsi, 4",
    "  jz .Llke_carry_\\state",
    "  LKE_NEXT .Llke_\\state\\()_t",
    ".endm",
    // the node enters the table, see `Exprs::enter`
    ".macro LKE_ENTER tag",
    "  mov edx, \\tag",
    "  crc32 rdx, qword ptr [r8 + rsi*8 + 8]",
    "  and edx, dword ptr [{MASK}]",
    "  cmp dword ptr [rbp + rdx*4], 0",
    "  jne 4f",
    "  mov [rbp + rdx*4], ebx",
    "3:",
    ".pushsection .text.lke_read_lines_far,\"ax\",@progbits",
    "4:",
    "  call .Llke_taken",
    // The pair is still in xmm2. Binders use body first, applications use function first.
    ".if \\tag == {APP}",
    "  vmovd eax, xmm2",
    "  vpextrd ecx, xmm2, 1",
    ".else",
    "  vmovd ecx, xmm2",
    "  vpextrd eax, xmm2, 1",
    ".endif",
    "  jmp 3b",
    ".popsection",
    ".endm",
    ".macro LKE_LEAVE",
    "  pop rbp",
    "  pop rbx",
    "  ret",
    ".endm",
    ".macro LKE_UNION state",
    ".Llke_sets_\\state:", // two different sets
    "  mov ecx, [r12 + rcx]", // both LKE_SETS sites pass rcx as the second id
    "  test eax, eax",
    "  jz 7f",
    "  test ecx, ecx",
    "  jz 8f",
    "  mov edx, eax",
    "  shl rdx, 32",
    "  or rdx, rcx",
    "  xor eax, eax",
    "  crc32 rax, rdx",
    "  and eax, {UNIONS} - 1",
    "  shl eax, 4",
    "  cmp rdx, [r15 + rax]",
    "  jne 9f",
    "  mov eax, [r15 + rax + 8]",
    "8:",
    "  LKE_DONE eax, \\state",
    "7:",
    "  LKE_DONE ecx, \\state",
    "9:",
    "  mov ecx, edx",
    "  shr rdx, 32",
    "  xchg ecx, edx",
    "  mov eax, {MISS}",
    "  jmp .Llke_leave_\\state",
    ".Llke_carry_\\state:",
    "  mov eax, {CARRY}",
    ".Llke_leave_\\state:",
    ".ifc \\state, chain",
    "  add eax, 256",
    ".endif",
    "  LKE_LEAVE",
    ".endm",
    // a binder's line up to the kind; rax is where the body's number begins; n: length of the kind
    ".macro LKE_PI n, state",
    ".ifc \\state, chain",
    "  vpxor ymm1, ymm15, [rdi - 32]", // the last line's number and end, this line's begin
    "  vpxor ymm1, ymm1, [{K} + 128]",
    "  vpor ymm13, ymm13, ymm1",
    ".else",
    "  vmovdqu xmm1, [rdi - 16]",
    "  vpxor xmm1, xmm1, [{K} + 160]",
    "  vpor ymm14, ymm14, ymm1",
    ".endif",
    "  vpaddb ymm15, ymm15, [{COUNT} + 3200 + rsi*8]",
    ".if \\n == 12",
    "  vmovdqa xmm1, [{K} + 176]",
    "  vpxor xmm1, xmm1, [rdi]",
    "  vpor ymm14, ymm14, ymm1",
    ".endif",
    "  lea rax, [rdi + 21 + \\n]",
    "  LKE_KIND \\n, pi",
    ".endm",
    ".macro LKE_LAM n, state",
    ".if \\n == 12", // `instImplicit` has a handler, `strictImplicit` looks the same up to here
    "  mov eax, {LAM0} + 2",
    "  cmp byte ptr [rdi + r10 + 14], 115",
    "  je .Llke_leave_\\state",
    ".endif",
    ".ifc \\state, chain",
    "  vpxor ymm1, ymm15, [rdi - 32]", // the last line's number and end
    "  vpand ymm1, ymm1, [{K} + 192]",
    "  vpor ymm13, ymm13, ymm1",
    ".endif",
    "  vpaddb ymm15, ymm15, [{COUNT} + 3200 + rsi*8]",
    "  mov eax, r10d",
    "  shl eax, 5",
    "  vpxor ymm1, ymm15, [rdi + r10 - 24]", // this line's number, see `Run::lam`
    "  vpxor ymm1, ymm1, [{LAM_TEXT} + rax]",
    "  vpand ymm1, ymm1, [{LAM_MASK} + rax]",
    "  vpor ymm14, ymm14, ymm1",
    "  lea rax, [rdi + r10 + 23 + \\n]",
    "  LKE_KIND \\n, lam",
    ".endm",
    ".macro LKE_KIND n, tag",
    "  vmovdqa ymm1, [{KIND_TEXT} + 32*\\n]",
    "  vpxor ymm1, ymm1, [rax - 32]",
    "  vpor ymm14, ymm14, ymm1",
    "  vpaddb ymm0, ymm10, [rax]", // the pattern from the body on
    "  vpmovmskb edx, ymm0",
    "  movzx edx, byte ptr [r14 + rdx]",
    "  jmp qword ptr [.Llke_\\tag\\()_t + rdx*8]",
    ".endm",
    // the body's number has b digits, the name's n
    ".macro LKE_BODY b, n, i, tag, state",
    "  vpsubb ymm0, ymm0, [{BODIES} + 64*\\i]", // `B,"name":N,"type":`
    "  vpsubusb ymm0, ymm0, [{BODIES} + 64*\\i + 32]",
    "  vpor ymm14, ymm14, ymm0",
    "  vpaddb xmm1, xmm10, [rax + \\b + \\n + 16]", // the type's number, and how many digits it has
    "  vpmovmskb edx, xmm1",
    "  tzcnt edx, edx",
    "  mov ecx, edx",
    "  shl ecx, 5",
    "  vpsubb xmm1, xmm1, [{TYPES} + \\tag\\()_at + rcx]",
    "  vpsubusb xmm1, xmm1, [{TYPES} + \\tag\\()_at + rcx + 16]",
    "  vpor ymm14, ymm14, ymm1",
    "  vmovq xmm2, qword ptr [rax + rdx + \\b + \\n + 16 - 8]", // type, body; name
    "  vmovhps xmm2, xmm2, qword ptr [rax + \\b - 8]",
    "  vmovq xmm3, qword ptr [rax + \\b + \\n]",
    "  vinserti128 ymm2, ymm2, xmm3, 1",
    "  vpsubusb ymm2, ymm2, [{THREE} + 320*\\i + rcx]",
    "  vpmaddubsw ymm2, ymm2, [{K} + 224]",
    "  vpmaddwd ymm2, ymm2, [{K} + 256]",
    "  vpackusdw ymm2, ymm2, ymm2",
    "  vpmaddwd ymm2, ymm2, [{K} + 288]",
    "  vpmaxud ymm12, ymm12, ymm2",
    "  lea rax, [rax + rdx + \\b + \\n + 16 + \\tag\\()_end]",
    "  vmovd ecx, xmm2",
    "  vpextrd edx, xmm2, 1",
    "  test byte ptr [r11 + rdx*8 + 29], {F_WIDE}",
    "  jnz .Llke_again",
    ".ifc \\tag, pi",
    "  lea rdi, [rax + r10]",
    ".else",
    "  mov rdi, rax",
    ".endif",
    "  vpand ymm3, ymm8, [r11 + rcx*8]", // the two records, see `Run::binder`
    "  vpand ymm4, ymm8, [r11 + rdx*8]",
    "  vpsubusb ymm3, ymm3, [{K} + 320]",
    "  vpsrlvq ymm4, ymm4, [{K} + 352]",
    "  vpsubusw ymm4, ymm4, [{K} + 384]",
    "  vpor ymm5, ymm3, ymm4",
    "  vpmaxuw ymm6, ymm3, ymm4",
    "  vpaddusb ymm3, ymm3, ymm4",
    "  vpand ymm11, ymm11, ymm3",
    "  vpblendd ymm5, ymm5, ymm6, 0x40",
    "  vpblendw ymm5, ymm5, ymm3, 0x80",
    "  vpaddusb ymm5, ymm5, [{K} + \\tag\\()_record]",
    "  vpblendd ymm5, ymm5, ymm2, 0x0C",
    "  vmovdqa [r8 + rsi*8], ymm5",
    "  mov [r8 + rsi*8 + 20], ebx",
    "  test dword ptr [r8 + rsi*8 + 26], 0x100FFFF", // closed, and no parameter of a level: no work
    "  jnz 2f",
    "  mov byte ptr [r8 + rsi*8 + 31], 0",
    "2:",
    "  mov rax, rdx",
    "  LKE_ENTER \\tag\\()_tag",
    "  LKE_SETS rax, rcx, \\state",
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
    "  vpaddb ymm15, ymm15, [{COUNT} + 3200 + rsi*8]",
    "  vpsubb ymm0, ymm0, [{LOW} + 32*\\i]", // the window
    "  vpsubusb ymm0, ymm0, [{SPAN} + 32*\\i]",
    "  vpor ymm14, ymm14, ymm0",
    "  vmovq xmm2, qword ptr [rdi + \\la + 6 + \\lf - 8]", // the numbers times 4: fn, arg, fn, arg
    "  vmovhps xmm2, xmm2, qword ptr [rdi + \\la - 8]",
    "  vpsubusb xmm2, xmm2, [{ENDS} + 16*\\i]",
    "  vpmaddubsw xmm2, xmm2, [{K}]",
    "  vpmaddwd xmm2, xmm2, [{K} + 16]",
    "  vpackusdw xmm2, xmm2, xmm2",
    "  vpmaddwd xmm2, xmm2, [{K} + 32]",
    ".if (\\la == 9) || (\\lf == 9)",
    "  vmovdqu xmm1, [rdi]",
    "  vpshufb xmm1, xmm1, [{LEADS} + 16*\\i]",
    "  vpsubusb xmm1, xmm1, [{K} + 96]",
    "  vpmulld xmm1, xmm1, [{K} + 112]",
    "  vpaddd xmm2, xmm2, xmm1",
    ".endif",
    "  lea rdi, [rdi + r10 + \\la + \\lf + 29]",
    "  vmovd eax, xmm2",
    "  vpextrd ecx, xmm2, 1",
    "  vpand ymm3, ymm9, [r11 + rax*8]", // the two records
    "  vpand ymm4, ymm8, [r11 + rcx*8]",
    "  vpor ymm5, ymm3, ymm4",
    "  vpmaxuw ymm6, ymm3, ymm4",
    "  vpaddusb ymm3, ymm3, ymm4",
    "  vpand ymm11, ymm11, ymm3",
    "  vpblendd ymm5, ymm5, ymm6, 0x40", // range
    "  vpblendw ymm5, ymm5, ymm3, 0x80", // nargs, work
    "  vpaddusb ymm5, ymm5, [{K} + 64]",
    "  vpblendd ymm5, ymm5, ymm2, 0x0C", // fn and arg
    "  vmovdqa [r8 + rsi*8], ymm5",
    "  mov edx, [r11 + rax*8 + 16]", // td
    // joined() leaves c zero. Only a Pi contributes a body. The speculative
    // index can be any u32, just like the child loads above. Invalid children
    // and functions without F_TD still go through children() or rollback.
    "  cmp byte ptr [r11 + rdx*8 + 28], {PI}",
    "  jne 6f",
    "  mov edx, [r11 + rdx*8 + 12]",
    "  mov [r8 + rsi*8 + 16], edx",
    "6:",
    "  LKE_ENTER {APP}",
    "  LKE_SETS rax, rcx, chain",
    ".endm",
    ".set pi_end, 23", // `},"ie":I}\n` and the 14 bytes in front of the next window
    ".set lam_end, 17",
    ".set pi_at, 0",
    ".set lam_at, 33*32",
    ".set pi_record, 416",
    ".set lam_record, 448",
    ".set pi_tag, {PI}",
    ".set lam_tag, {LAM}",
    ".pushsection .text.lke_read_lines,\"ax\",@progbits",
    ".p2align 5",
    ".type lke_read_lines,@function",
    "lke_read_lines:",
    "  push rbx",
    "  push rbp",
    "  mov ebx, esi", // the node at j
    "  add ebx, dword ptr [{END}]",
    "  movabs rbp, {FTAB}",
    "  test eax, eax",
    "  jnz .Llke_chain",
    "  LKE_NEXT .Llke_free_t",
    ".Llke_chain:",
    "  LKE_NEXT .Llke_chain_t",
    "  LKE_UNION chain",
    "  LKE_UNION free",
    ".Llke_again:",
    "  vpsubb ymm15, ymm15, [{COUNT} + 3200 + rsi*8]",
    "  mov eax, {AGAIN}",
    "  LKE_LEAVE",
    // the slot rdx has a node already: the next free one, unless one on the way says the same as this node. Then the
    // file repeats itself; the run counts as wrong, and the cursor finds the same (`Exprs::enter`)
    ".Llke_taken:",
    "  mov rax, [r8 + rsi*8 + 8]",
    "  mov ecx, [rbp + rdx*4]", // caller established this slot is occupied
    "2:",
    "  cmp rax, [r11 + rcx*8 + 8]",
    "  je 5f",
    "3:",
    "  inc edx",
    "  and edx, dword ptr [{MASK}]",
    "  mov ecx, [rbp + rdx*4]",
    "  test ecx, ecx",
    "  jnz 2b",
    "  mov [rbp + rdx*4], ebx",
    "  ret",
    "5:",
    "  movzx ecx, byte ptr [r11 + rcx*8 + 28]",
    "  cmp cl, [r8 + rsi*8 + 28]",
    "  jne 3b",
    ".if {TWINS} == 0",
    "  vpcmpeqd ymm14, ymm14, ymm14",
    ".endif",

    "  ret",
    ".Llke_other_chain:",
    "  add eax, 256",
    ".Llke_other_free:",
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
    ".endr",
    ".endr",
    ".irp b, 1,2,3,4,5,6,7,8",
    ".irp n, 1,2,3,4,5,6,7",
    ".p2align 4",
    ".Llke_pi_\\b\\()_\\n:",
    "  LKE_BODY \\b, \\n, ((\\b-1)*7+\\n-1), pi, chain",
    ".p2align 4",
    ".Llke_lam_\\b\\()_\\n:",
    "  LKE_BODY \\b, \\n, ((\\b-1)*7+\\n-1), lam, free",
    ".endr",
    ".endr",
    ".size lke_read_lines, . - lke_read_lines",
    ".popsection",
    ".pushsection .rodata.lke_read_lines,\"a\",@progbits",
    ".p2align 3",
    ".Llke_free_t:",
    ".quad .Llke_other_free",
    ".irp la, 1,2,3,4,5,6,7,8,9",
    ".irp lf, 1,2,3,4,5,6,7,8,9",
    ".quad .Llke_0_\\la\\()_\\lf",
    ".endr",
    ".endr",
    ".quad .Llke_lam_7_free, .Llke_lam_8_free, .Llke_lam_12_free, .Llke_pi_7_free, .Llke_pi_8_free, .Llke_pi_12_free",
    ".rept 168",
    ".quad .Llke_other_free",
    ".endr",
    ".Llke_chain_t:",
    ".quad .Llke_other_chain",
    ".irp la, 1,2,3,4,5,6,7,8,9",
    ".irp lf, 1,2,3,4,5,6,7,8,9",
    ".quad .Llke_1_\\la\\()_\\lf",
    ".endr",
    ".endr",
    ".quad .Llke_lam_7_chain, .Llke_lam_8_chain, .Llke_lam_12_chain, .Llke_pi_7_chain, .Llke_pi_8_chain, .Llke_pi_12_chain",
    ".rept 168",
    ".quad .Llke_other_chain",
    ".endr",
    ".Llke_pi_t:",
    ".rept 100",
    ".quad .Llke_again",
    ".endr",
    ".irp b, 1,2,3,4,5,6,7,8",
    ".irp n, 1,2,3,4,5,6,7",
    ".quad .Llke_pi_\\b\\()_\\n",
    ".endr",
    ".endr",
    ".rept 100",
    ".quad .Llke_again",
    ".endr",
    ".Llke_lam_t:",
    ".rept 100",
    ".quad .Llke_again",
    ".endr",
    ".irp b, 1,2,3,4,5,6,7,8",
    ".irp n, 1,2,3,4,5,6,7",
    ".quad .Llke_lam_\\b\\()_\\n",
    ".endr",
    ".endr",
    ".rept 100",
    ".quad .Llke_again",
    ".endr",
    ".popsection",
    BODIES = sym BODIES, TYPES = sym TYPES, THREE = sym THREE, KIND_TEXT = sym KIND_TEXT, LAM_TEXT = sym LAM_TEXT, LAM_MASK = sym LAM_MASK,
    END = sym END, MASK = sym MASK, FTAB = const FTAB_AT, TWINS = const cfg!(twins) as u32, APP = const APP, LAM = const LAM, PI = const PI,
    F_WIDE = const F_WIDE, AGAIN = const AGAIN, LAM0 = const LAM0,
    K = sym K, COUNT = sym COUNT, LOW = sym LOW, SPAN = sym SPAN, ENDS = sym ENDS, LEADS = sym LEADS,
    UNIONS = const UNIONS, CARRY = const CARRY, MISS = const MISS,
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

/// What stays between two runs.
pub struct Fast {
    /// the state of the last run, if the next node is `next`
    next: u32,
    end: u32,
    j: isize,
    li: usize,
    text: V,
    /// names: `{"in":N,"str":{"pre":`, N the number of the name before `name`, its last digit in byte 15; see `text_of`
    name: u32,
    name_text: V,
    name_from: V, // the bytes of it that count
    /// lists of levels by their text
    lists: Vec<List>,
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

#[derive(Clone, Copy)]
struct List {
    key: [u64; 2], // the text between the brackets, 15 bytes at most
    us: LevelsId,
    len: u32,
    set: u32, // its parameters, as `lpset`
    known: bool,
}
const LISTS: usize = if cfg!(tiny) { 2 } else { 1 << 10 };
const STR: &[u8; 14] = b",\"str\":{\"pre\":";
const NUM: &[u8; 12] = b",\"num\":{\"i\":";
/// What a line with `num` has against one with `str`, and the bytes where that matters.
const NUM_STR: ([u8; 32], [u8; 32]) = {
    let (mut x, mut m, mut i) = ([0; 32], [255; 32], 0);
    while i < 16 {
        if i < NUM.len() {
            x[16 + i] = STR[i] ^ NUM[i]
        } else {
            m[16 + i] = 0
        }
        i += 1;
    }
    (x, m)
};
impl Default for Fast {
    fn default() -> Fast {
        let none = List { key: [0; 2], us: 0, len: 0, set: 0, known: false };
        Fast {
            next: 0,
            end: 0,
            j: 0,
            li: 0,
            text: v([0; 32]),
            name: 0,
            name_text: v([0; 32]),
            name_from: v([0; 32]),
            lists: vec![none; LISTS],
            filled: 0,
            slow: 0,
            taken_back: 0,
            kept: 0,
        }
    }
}
impl Fast {
    /// Make `name_text` for the name `next`, 100 .. 10^9.
    #[cold]
    #[inline(never)]
    fn begin_name(&mut self, next: u32) {
        name_limit(next as usize);
        let (text, digits) = text_of(next);
        let t: [u8; 32] = unsafe { std::mem::transmute(text) };
        let at = 16 - digits - 6;
        let t = put(put(t, 16, STR), at, b"{\"in\":");
        let mut from = [0; 32];
        from[at..16 + STR.len()].fill(255);
        (self.name, self.name_text, self.name_from) = (next, v(t), v(from));
    }
    /// The running number is `next`, a hundred or more.
    #[cold]
    #[inline(never)]
    fn begin(&mut self, first: u32) {
        let next = number_of(first) - 1;
        let c = 100 - next % 100;
        self.j = c as isize * -4;
        self.end = first + id_of(c);
        (self.text, self.li) = text_of(next);
        self.next = first;
        if self.filled >> self.li & 1 == 0 {
            fill(self.li);
            self.filled |= 1 << self.li;
        }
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
    let set = |m: u32, class: u8| unsafe { *CLASS.add(m as usize) = class };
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
                set(all(0, &[nines(la), fun, nines(lf), ie, nines(li), end, n]), ((la - 1) * 9 + lf) as u8)
            }
        }
    }
    let nine = if li == 9 { NINE } else { 0 };
    let (name, ty) = (bits(",\"name\":"), bits(",\"type\":"));
    for (k, kind) in KINDS.iter().enumerate() {
        let kind = bits(&format!("\"binderInfo\":\"{}\",\"body\":", std::str::from_utf8(kind).unwrap()));
        for body in 1..10 {
            set(
                all(HEAD, &[bits("{\"ie\":"), nines(li), bits(",\"lam\":{"), kind, nines(body), name]),
                LAM0 + nine + k.min(2) as u8,
            );
            set(
                all(HEAD, &[bits("{\"forallE\":{"), kind, nines(body), name]),
                if k == 3 { 0 } else { PI0 + nine + k as u8 },
            );
        }
    }
    for i in 0..56 {
        for lt in 1..=8 {
            set(
                all(0, &[nines(i / 7 + 1), name, nines(i % 7 + 1), ty, nines(lt), ie, nines(li), end]),
                BODY0 + i as u8,
            );
            for &n in &next {
                set(
                    all(0, &[nines(i / 7 + 1), name, nines(i % 7 + 1), ty, nines(lt), bits("}}\n"), n]),
                    BODY0 + i as u8,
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
            let (lo, hi) = (w.lo, w.hi);
            // a line has more than 16 bytes
            let most = self.ex.filed() + (hi - lo) / 16;
            if most >= number_of(F_END) as usize {
                return Ok(false);
            }
            self.ex.room(most);
            let to = unsafe { self.run(t, w.ptr().add(lo)) };
            let to = to as usize - w.ptr() as usize;
            if t.fast.slow != 0 {
                t.fast.slow = to;
            } else if to != lo {
                w.lo = to;
                return Ok(true);
            }
        }
        let from = unsafe { w.ptr().add(w.lo) };
        let mut c = Cur(from);
        match self.read_canonical(t, &mut c) {
            None => Ok(false),
            Some(r) => {
                r?;
                w.lo += c.0 as usize - from as usize;
                Ok(true)
            }
        }
    }
    /// The levels of a list as they stand in the file, the brackets around them: its number, length and set of
    /// parameters.
    #[cold]
    #[inline(never)]
    fn level_list_of(&mut self, levels: &[LevelId], mut c: Cur) -> Option<(LevelsId, u32, u32)> {
        c.0 = unsafe { c.0.sub(1) };
        let mut ls = vec![];
        c.list(|i| Some(ls.push(*levels.get(i as usize)?)))?;
        let us = self.lv.mk_list(&ls);
        Some((us, ls.len() as u32, self.list_lps(us)))
    }
    /// Lines with names from p on, as many as come: where the first other line begins.
    #[inline(never)]
    unsafe fn names(&mut self, t: &mut Tables, p: *const u8) -> *const u8 {
        let mut p = p;
        let mut next = t.names.len() as u32;
        if !(100..1_000_000_000).contains(&next) {
            name_limit(t.names.len());
            let mut c = Cur(p);
            return if self.line_name(t, &mut c).is_some() { c.0 } else { p };
        }
        if t.fast.name != next || next % 100 == 0 {
            t.fast.begin_name(next)
        }
        let (mut text, mut from) = (t.fast.name_text, t.fast.name_from);
        let mut k = next as usize % 100;
        loop {
            let now = _mm256_add_epi8(text, *(COUNT.0.as_ptr() as *const V).add(k));
            // the byte of `text` where the line begins
            let begin = _tzcnt_u32(_mm256_movemask_epi8(from) as u32) as usize;
            let q = p.sub(begin);
            let x = _mm256_and_si256(_mm256_xor_si256(load(q), now), from);
            let id = if _mm256_testz_si256(x, x) != 0 {
                let mut c = Cur(q.add(16 + STR.len()));
                let id = self.name_str(t, &mut c);
                (id, c.0)
            } else {
                if _mm256_testz_si256(_mm256_xor_si256(x, v(NUM_STR.0)), v(NUM_STR.1)) == 0 {
                    break;
                }
                let mut c = Cur(q.add(16 + NUM.len()));
                let id = self.name_num(t, &mut c);
                (id, c.0)
            };
            let (Some(id), to) = id else { break };
            t.names.push(id);
            (p, text) = (to, now);
            next += 1;
            k += 1;
            if k == 100 {
                t.fast.begin_name(next);
                (text, from, k) = (t.fast.name_text, t.fast.name_from, 0);
            }
        }
        (t.fast.name, t.fast.name_text) = (next, text);
        p
    }
    /// Template lines, names and constants from p on. The answer is where the first other line begins; if `slow` is set
    /// then, nothing was read, and the lines before that place hold one that is no template line.
    #[inline(never)]
    unsafe fn run(&mut self, t: &mut Tables, p: *const u8) -> *const u8 {
        let (first, names) = (self.ex.nfile, t.names.len());
        if t.fast.next != first {
            if first <= id_of(100) {
                return p;
            }
            t.fast.begin(first);
        }
        let f = &t.fast;
        let mut s = Run {
            q: p.add(HEAD),
            j: f.j,
            end: f.end,
            nodes: rec(f.end) as *mut u8,
            lps: lps(f.end),
            up: opaque(_mm256_set1_epi8(UP as i8)),
            first: opaque(v(const { joined(true) })),
            other: opaque(v(const { joined(false) })),
            li: f.li,
            text: f.text,
            bad: _mm256_setzero_si256(),
            bad_text: _mm256_setzero_si256(),
            ok: _mm256_set1_epi8(-1),
            most: _mm256_setzero_si256(),
            sets: &mut self.facts.lp,
            names: names as u32 * 4,
            ex: &mut self.ex,
        };
        let repeats = self.ex.repeats;
        END.store(s.end, Relaxed);
        MASK.store(self.ex.ftab as u32 - 1, Relaxed);
        let li = s.li;
        let mut chain = false; // the last line's number and end are still to be compared
        loop {
            let (mut why, a, b) = s.lines(chain);
            chain = why > 255;
            if why == AGAIN {
                let x = _mm256_movemask_epi8(_mm256_add_epi8(load(s.q), s.up)) as u32;
                why = *CLASS.add(x as usize) as u32;
            }
            match why & 255 {
                CARRY => {}
                MISS => {
                    *s.lps.byte_offset(s.j) = (*s.sets).union(a, b);
                    s.j += 4;
                }
                82 | 92 => s.lam::<0>(&mut chain),
                83 | 93 => s.lam::<1>(&mut chain),
                84 | 94 => s.lam::<2>(&mut chain),
                85 | 95 => s.pi::<0>(&mut chain),
                86 | 96 => s.pi::<1>(&mut chain),
                87 | 97 => s.pi::<2>(&mut chain),
                _ => {
                    let begin = (s.q.sub(HEAD) as *const u64).read_unaligned();
                    if begin == u64::from_le_bytes(*b"{\"const\"") {
                        if !s.constant(self, t, &mut chain) {
                            break;
                        }
                    } else {
                        if begin << 16 != u64::from_le_bytes(*b"\0\0{\"in\":") {
                            break;
                        }
                        s.named();
                        let to = self.names(t, s.q.sub(HEAD));
                        if chain {
                            s.last()
                        }
                        chain = false;
                        if s.q == to.add(HEAD) {
                            break;
                        }
                        s.q = to.add(HEAD);
                        s.names = t.names.len() as u32 * 4;
                    }
                }
            }
            if s.j == 0 {
                if chain {
                    s.last()
                }
                chain = false;
                if !s.carry() {
                    break;
                }
            }
        }
        if chain {
            s.last()
        }
        s.named();
        let end = s.own();
        let f = &mut t.fast;
        (f.next, f.end, f.j, f.text) = (end, s.end, s.j, s.text);
        if s.li != li {
            f.next = 0
        }
        // the differences
        let mut from = [0u8; 32];
        for x in &mut from[9 - li..] {
            *x = 255
        }
        let bad = _mm256_or_si256(s.bad, _mm256_and_si256(s.bad_text, v(from)));
        let ok = _mm256_extract_epi8::<29>(s.ok) as u8 & (F_OK | F_TD) == F_OK | F_TD;
        self.ex.nfile = end;
        if _mm256_testz_si256(bad, bad) == 0 || !ok && !self.children(first) {
            self.take_back(first);
            t.names.truncate(names);
            self.ex.repeats = repeats;
            t.fast.taken_back += 1;
            (t.fast.next, t.fast.slow) = (0, 1);
        } else {
            t.fast.kept += number_of(end - first) as u64 + (t.names.len() - names) as u64;
        }
        s.q.sub(HEAD)
    }
    /// Something is odd with the children in this run. False: one of them does not come earlier. Else a LET, PROJ or
    /// NAT was applied: its `c` is no td and was taken for one, and the flags show it.
    #[cold]
    fn children(&mut self, first: u32) -> bool {
        for n in ids(first, self.ex.nfile) {
            let r = unsafe { &mut *rec(n) };
            if r.tag == CONST {
                continue;
            }
            if r.a.max(r.b) >= n || r.a.min(r.b) == 0 {
                return false;
            }
            if r.tag == APP {
                r.c = Kernel::app_td(nd(r.a))
            }
            r.flags |= F_OK | F_TD;
        }
        true
    }
    #[cold]
    fn take_back(&mut self, first: u32) {
        let n = number_of(self.ex.nfile - first) as usize;
        self.ex.leave(first, self.ex.nfile);
        unsafe {
            clear(rec(first) as usize, n * 32);
            clear(lps(first) as usize, n * 4);
        }
        self.ex.nfile = first;
        if self.facts.unknown >= first {
            self.facts.unknown = 0
        }
    }
}
