//! Engine: closures to nodes. Loose variables get the nodes of an environment in the pool, level parameters a
//! substitution; a lambda that comes to the head of a spine is applied on the way, a projection of a visible
//! constructor application becomes the field.
use crate::clo::*;
use crate::engine::*;
use crate::heap::*;
use crate::info::*;
use crate::kernel::*;
use std::arch::x86_64::*;

/// An entry of the pool with this bit is no node but an argument that is not built yet: `th[late(entry)]`. There are
/// fewer of them than words in the pool (each stands in one; `POOL`).
pub const LATE: u32 = 1;
const _: () = assert!(LATE < NU && POOL < 1 << 30);
/// Which of the variables 0 .. 7 of an environment are late, variable i in bit i. The highest lies
/// first; p lies over the context.
#[inline(always)]
pub(crate) unsafe fn late8(p: *const u32) -> u64 {
    const { assert!(LATE == 1) } // its lowest bit goes to the sign
    let v = _mm256_loadu_si256(p.sub(7) as *const __m256i);
    let v = _mm256_permute4x64_epi64::<0x4E>(_mm256_shuffle_epi32::<0x1B>(v));
    _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_slli_epi32::<31>(v))) as u64
}
#[inline(always)]
pub(crate) fn late(v: u32) -> usize {
    number_of(v) as usize
}
/// The entry for the last one of `th`.
#[inline(always)]
pub(crate) fn as_late(th: &[Clo]) -> u32 {
    #[cfg(audit)]
    if th.len() >= 1 << 30 {
        limit("AUDIT: more arguments that wait than an entry can name")
    }
    id_of(th.len() as u32 - 1) | LATE
}
const MEMO_WORK: u8 = 2;
/// Words in the keys of the memo below many binders.
const DEEP: usize = if cfg!(tiny) { 1 << 8 } else { 1 << 24 };
/// So many closures of the walk's slots one question builds without a memo: most questions have a few.
const OWN: u32 = if cfg!(any(tiny, audit)) { 0 } else { 64 };

const _: () = assert!(DEPTH > 128);
#[inline(always)]
unsafe fn lanes8(p: *const u32, m: u64, s: u32) -> __m256i {
    let bits = _mm256_setr_epi32(128, 64, 32, 16, 8, 4, 2, 1);
    let on = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((m >> s) as i32), bits), bits);
    _mm256_and_si256(_mm256_loadu_si256(p.sub(s as usize + 7) as *const __m256i), on)
}

#[cfg(audit)]
mod again {
    thread_local! { pub static ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) } }
    /// Off again also when a made-up question is dropped half way.
    pub struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            ON.set(false)
        }
    }
}

impl Kernel {
    /// Audit build: a memo said y; the node is made once more from its parts. What the memo says to the parts is judged
    /// where it is asked otherwise.
    #[cfg(audit)]
    #[inline(never)]
    pub(crate) fn e_hit(&mut self, who: &str, y: u32, f: impl FnOnce(&mut Kernel) -> u32) {
        if again::ON.get() || self.audit_skip() {
            return;
        }
        again::ON.set(true);
        let off = again::Off;
        let x = f(self);
        drop(off);
        if x != y && !self.same_term(x, y) {
            limit(&format!("AUDIT: {who} gave another term:\n  {}\n  {}", self.show(y, 6), self.show(x, 6)))
        }
    }
    /// `--cfg shadow`: every instantiation of the loop is made again by the recursion, which has memos of its own, in
    /// the same heap: the same id is the same term.
    #[cfg(all(shadow, not(audit)))]
    #[inline(never)]
    pub(crate) fn e_hit(&mut self, who: &str, y: u32, f: impl FnOnce(&mut Kernel) -> u32) {
        if who != "the loop of instantiation" {
            return;
        }
        static mut N: [u64; 2] = [0; 2];
        let x = f(self);
        unsafe {
            N[0] += 1;
            if x != y {
                N[1] += 1;
                if !self.same_term(x, y) {
                    println!("SHADOW: another term:\n  {}\n  {}", self.show(y, 6), self.show(x, 6));
                    std::process::exit(3)
                }
            }
            if N[0] & 0xFFFF == 0 {
                eprintln!(
                    "shadow: {} calls made twice, {} with another id of the same term, {} wrong questions",
                    N[0],
                    N[1],
                    crate::engine_loop::asked()
                )
            }
        }
    }
    #[cfg(not(any(audit, shadow)))]
    #[inline(always)]
    pub(crate) fn e_hit(&mut self, _who: &str, _y: u32, _f: impl FnOnce(&mut Kernel) -> u32) {}
    /// Loose variables from d on are the entries pool[off .. off + len] (nodes without loose variables, variable 0 the
    /// last one); level parameters are read through ls.
    #[inline(always)]
    pub(crate) fn e_inst(&mut self, n: u32, off: u32, len: u32, ls: u32, d: u32) -> u32 {
        let p = unsafe { self.en.pool.as_ptr().add((off + len) as usize).wrapping_sub(1) };
        debug_assert!(d == 0);
        self.l_inst::<true>(n, p, ls)
    }
    /// The same where no entry is a thunk.
    #[inline(always)]
    pub(crate) fn e_inst_c(&mut self, n: u32, off: u32, len: u32, ls: u32) -> u32 {
        let p = unsafe { self.en.pool.as_ptr().add((off + len) as usize).wrapping_sub(1) };
        self.l_inst::<false>(n, p, ls)
    }
    /// The recursion: what the loop (`engine_loop.rs`) leaves to it, and the partner that judges it.
    #[inline(always)]
    pub(crate) fn e_sub(&mut self, n: u32, p: *const u32, ls: u32, d: u32) -> u32 {
        let r = nd(n);
        if r.bound_by(d) && (ls == 0 || r.flags & F_LP == 0) {
            return n;
        }
        if r.tag == BVAR {
            if r.a as usize >= crate::clo::DEPTH {
                limit("too many open binders")
            }
            return self.e_slot(p, r.a - d);
        }
        self.e_go(n, p, ls, d)
    }
    /// Variable i of an environment, built.
    #[inline(always)]
    pub(crate) fn e_slot(&mut self, p: *const u32, i: u32) -> u32 {
        let v = unsafe { *p.sub(i as usize) };
        if v & LATE == 0 {
            return v;
        }
        let v = self.e_thunk(v);
        unsafe { *(p.sub(i as usize) as *mut u32) = v };
        v
    }
    #[inline(never)]
    pub(crate) fn e_thunk(&mut self, v: u32) -> u32 {
        let i = late(v);
        #[cfg(any(audit, debug_assertions))]
        if i >= self.en.th.len() {
            limit("AUDIT: a thunk that is not in the table")
        }
        // a LATE id names an entry that was pushed in this question and never removed while it is read
        let c = unsafe { *self.en.th.get_unchecked(i) };
        // a delayed argument may name the next one, millions deep: `e_inst` builds them before the loop asks for the stack
        crate::tables::deep();
        if c.len == 0 && c.ls == 0 {
            if c.n & LATE == 0 {
                return c.n;
            }
            let y = self.e_thunk(c.n);
            unsafe { self.en.th.get_unchecked_mut(i).n = y };
            return y;
        }
        let y = self.e_inst(c.n, c.off, c.len, c.ls, 0);
        unsafe {
            let p = self.en.th.as_mut_ptr().add(i);
            _mm_storeu_si128(p as *mut __m128i, _mm_cvtsi32_si128(y as i32));
        }
        y
    }
    #[inline(never)]
    fn e_go(&mut self, n: u32, p: *const u32, ls: u32, d: u32) -> u32 {
        let r = nd(n);
        if r.tag == CONST || r.tag == SORT {
            let i = unsafe { _mm_crc32_u64(ls as u64, n as u64) } as usize & (NCB - 1);
            let e = unsafe { *self.en.nc.get_unchecked(i) };
            if e[0] == n && e[1] == ls {
                return e[2];
            }
            let y = if r.tag == CONST {
                let l = self.lv.sub_list(r.b, ls);
                self.mk_const(r.a, l)
            } else {
                let l = self.lv.sub_level(r.a, ls);
                self.mk_sort(l)
            };
            self.en.nc[i] = [n, ls, y];
            return y;
        }
        self.e_deep();
        let lsk = if r.flags & F_LP != 0 { ls } else { 0 };
        if r.tag == APP && d == 0 {
            let hr = nd(r.head);
            if hr.tag == LAM {
                return self.e_go_redex(n, hr, p, ls);
            }
            if hr.tag == BVAR {
                let v = self.e_slot(p, hr.a);
                if nd(v).tag == LAM {
                    return self.e_go_beta(n, v, p, ls);
                }
            }
        }
        if d >= crate::heap::MASK_BITS && r.work >= MEMO_WORK {
            return self.e_go_deep(n, r, p, lsk, d);
        }
        let memo = r.work >= MEMO_WORK && d < crate::heap::MASK_BITS;
        let (mut slot, mut key, mut big) = (0, [0u32; 4], false);
        if memo {
            // What kind of key it is depends on the node and on d alone (and on whether p is in the context, which the
            // key shows): two kinds for one question could make two environments look the same.
            let m = r.mask >> d;
            let s0 = (m | 1 << 63).trailing_zeros();
            let pos = (p as usize).wrapping_sub(self.en.pool.as_ptr() as usize) / 4;
            unsafe {
                let mut h = _mm_crc32_u64((lsk << 6 | d) as u64, n as u64);
                if pos < DEPTH {
                    // nodes of the context: the cell of the lowest variable names all of them, at any depth; 0 when
                    // none is read (a wide mask may name some all the same)
                    key = [
                        if m == 0 || r.bound_by(d) { 0 } else { *self.en.cid.get_unchecked(pos - s0 as usize) },
                        u32::MAX,
                        0,
                        0,
                    ];
                    h = _mm_crc32_u64(h, key[0] as u64);
                } else if m >> s0 < 16 && r.range as u32 <= crate::heap::MASK_BITS {
                    // up to four neighbours
                    let v: [u64; 2] = std::mem::transmute(self.e_lanes4(p, m >> s0, s0));
                    h = _mm_crc32_u64(_mm_crc32_u64(h, v[0]), v[1]);
                    key = std::mem::transmute(v);
                } else if m.count_ones() > 4 || r.range as u32 > crate::heap::MASK_BITS {
                    big = true;
                    if r.range as u32 <= crate::heap::MASK_BITS {
                        let mut s = s0;
                        while s < 64 && m >> s != 0 {
                            let v: [u64; 4] = std::mem::transmute(self.e_lanes8(p, m, s));
                            h = _mm_crc32_u64(_mm_crc32_u64(_mm_crc32_u64(_mm_crc32_u64(h, v[0]), v[1]), v[2]), v[3]);
                            s += 8;
                        }
                    } else {
                        let mut m = m;
                        while m != 0 {
                            h = _mm_crc32_u64(h, self.e_slot(p, m.trailing_zeros()) as u64);
                            m &= m - 1
                        }
                        for i in d.max(crate::heap::MASK_BITS - 1)..r.extent() {
                            h = _mm_crc32_u64(h, self.e_slot(p, i - d) as u64)
                        }
                    }
                } else {
                    let (mut m, mut j) = (m, 0);
                    while m != 0 {
                        let v = self.e_slot(p, m.trailing_zeros());
                        *key.get_unchecked_mut(j) = v;
                        j += 1;
                        h = _mm_crc32_u64(h, v as u64);
                        m &= m - 1;
                    }
                }
                slot = h as usize & ((1 << IMB) - 1);
                let e = *self.en.im.get_unchecked(slot);
                if e.n == n && e.dls == lsk << 6 | d && e.kind == 0 {
                    if if big { e.e[1] == u32::MAX - 1 && self.e_big_key_eq(e.e[0], r, d, p) } else { e.e == key } {
                        self.e_hit("the memo of instantiation", e.r, |k| k.e_parts(n, r, p, lsk, d));
                        return e.r;
                    }
                }
            }
        }
        let y = self.e_parts(n, r, p, lsk, d);
        if memo {
            if big {
                key = [self.e_big_key(r, d, p), u32::MAX - 1, 0, 0]
            }
            unsafe { *self.en.im.get_unchecked_mut(slot) = IMemo { n, dls: lsk << 6 | d, e: key, r: y, kind: 0 } }
        }
        y
    }
    /// `e_go` below so many binders that the mask says nothing. Rare, so its memo may be dear: a map that loses
    /// nothing until it is full. Without it a term with sharing would be read once for each of its paths, which no
    /// budget counts. Its key is the whole question: the node, the levels, the binders, and every entry the node can
    /// read, as they lie there.
    ///
    /// An entry that is read is a node by then, not a thunk: the way here leads over a node at the last depth that has
    /// a mask, with at least this node's `work`, and whoever reads that one builds every entry it reads (its key names
    /// them; the loop builds them before it begins; the context has no thunks). So nothing is built in its place while
    /// the answer is made, and the key is the same afterwards. A thunk between them that nobody reads makes the key
    /// finer than it need be, never coarser. Should an entry be built late all the same, the key that is kept is the
    /// one with the node in it: a thunk's number means another term in the next question.
    #[inline(never)]
    fn e_go_deep(&mut self, n: u32, r: &Rec, p: *const u32, lsk: u32, d: u32) -> u32 {
        if r.extent() as usize >= crate::clo::DEPTH {
            limit("too many open binders")
        }
        #[cfg(audit)]
        {
            if !self.en.deep.is_empty() && self.en.deep_era != self.ex.era {
                limit("AUDIT: the memo below many binders names nodes that are gone")
            }
            self.en.deep_era = self.ex.era
        }
        let len = (r.extent()).saturating_sub(d) as usize;
        let key = |k: &mut Vec<u32>| {
            k.clear();
            k.extend([n, lsk, d]);
            for i in 0..len {
                k.push(unsafe { *p.sub(i) })
            }
        };
        let mut k = Vec::with_capacity(len + 3);
        key(&mut k);
        if let Some(&y) = self.en.deep.get(&k[..]) {
            self.e_hit("the memo below many binders", y, |s| s.e_parts(n, r, p, lsk, d));
            return y;
        }
        #[cfg(audit)]
        let before = k.clone();
        let y = self.e_parts(n, r, p, lsk, d);
        key(&mut k);
        #[cfg(audit)]
        if k != before {
            limit("AUDIT: an entry was built below many binders")
        }
        // a key is as long as the environment is: what is bounded is the words. Emptied, not declined: without a memo
        // the answer is the same
        if self.en.deep_words + k.len() > DEEP {
            self.en.e_deep_forget()
        }
        self.en.deep_words += k.len();
        self.en.deep.insert(k.into_boxed_slice(), y);
        y
    }
    /// The slots of the variables s0 .. s0 + 3 that are in m (its bit 0 is s0), the last one first, 0 for the others. p
    /// is over the context, so there is room below.
    #[inline(always)]
    unsafe fn e_lanes4(&mut self, p: *const u32, m: u64, s0: u32) -> __m128i {
        let at = p.sub(s0 as usize + 3) as *const __m128i;
        let bits = _mm_setr_epi32(8, 4, 2, 1);
        let on = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32(m as i32), bits), bits);
        let v = _mm_and_si128(_mm_loadu_si128(at), on);
        if _mm_testz_si128(v, _mm_set1_epi32(LATE as i32)) != 0 {
            return v;
        }
        self.e_slots(p, m << s0);
        _mm_and_si128(_mm_loadu_si128(at), on)
    }
    /// The slots of the variables s .. s + 7 that are in m, the last one first, 0 for the others. p is over the
    /// context, so there is room below.
    #[inline(always)]
    unsafe fn e_lanes8(&mut self, p: *const u32, m: u64, s: u32) -> __m256i {
        let v = lanes8(p, m, s);
        if _mm256_testz_si256(v, _mm256_set1_epi32(LATE as i32)) != 0 {
            return v;
        }
        self.e_slots(p, m);
        lanes8(p, m, s)
    }
    /// The slots of m that are not built yet get built, the lowest variable first. Each word is read when its turn
    /// comes: building one slot may build another of the same environment.
    #[inline(never)]
    pub(crate) fn e_slots(&mut self, p: *const u32, mut m: u64) {
        while m != 0 {
            let i = m.trailing_zeros();
            if unsafe { *p.sub(i as usize) } & LATE != 0 {
                self.e_late(p, i)
            }
            m &= m - 1
        }
    }
    /// Variable i of an environment, which is not built yet, gets built.
    #[inline(never)]
    pub(crate) fn e_late(&mut self, p: *const u32, i: u32) {
        let q = unsafe { p.sub(i as usize) as *mut u32 };
        let y = self.e_thunk(unsafe { *q });
        unsafe { *q = y }
    }
    /// `e_slots` for a mask of more than eight bits: which slots of a window are late is one question. p lies over the
    /// context, so there is room below for the last window.
    #[inline(never)]
    pub(crate) fn e_slots_wide(&mut self, p: *const u32, m: u64) {
        let mut s = 0;
        while s < u64::BITS && m >> s != 0 {
            let late = unsafe { late8(p.sub(s as usize)) } & m >> s;
            if late != 0 {
                self.e_slots(p, late << s)
            }
            s += 8
        }
    }
    /// `e_sub` in the context itself (the first cells of the pool): there is no level to put in and everything is
    /// built, so the table `cm` is asked where the call stands. Its key: the node, the binders passed, and the cell of
    /// the lowest variable, which names every variable the node reads.
    #[inline(always)]
    pub(crate) fn e_sub_ctx(&mut self, n: u32, p: *const u32, d: u32) -> u32 {
        let r = nd(n);
        if r.bound_by(d) {
            return n;
        }
        // a wide mask may name variables the node does not have
        if r.flags & F_WIDE != 0 || d >= crate::heap::MASK_BITS {
            return self.e_sub(n, p, 0, d);
        }
        if r.tag == BVAR {
            return unsafe { *p.sub((r.a - d) as usize) };
        }
        unsafe {
            let pos = p.offset_from(self.en.pool.as_ptr()) as usize;
            let id = *self.en.cid.get_unchecked(pos - (r.mask >> d).trailing_zeros() as usize);
            let key = n as u64 | (id as u64) << 32;
            let i = _mm_crc32_u64(d as u64, key) as usize & ((1 << CMB) - 1);
            let e = self.en.cm.as_ptr().add(i);
            if (e as *const u64).read() == key && (*e)[2] == d {
                let y = (*e)[3];
                self.e_hit("the memo of the context", y, |k| k.e_ctx_new(n, p, d));
                return y;
            }
            let y = self.e_ctx_new(n, p, d);
            *self.en.cm.get_unchecked_mut(i) = [n, id, d, y];
            y
        }
    }
    #[inline(never)]
    fn e_ctx_new(&mut self, n: u32, p: *const u32, d: u32) -> u32 {
        self.e_deep();
        let r = nd(n);
        match r.tag {
            APP => {
                if d == 0 {
                    let hr = nd(r.head);
                    if hr.tag == LAM {
                        return self.e_go_redex(n, hr, p, 0);
                    }
                    if hr.tag == BVAR {
                        let v = unsafe { *p.sub(hr.a as usize) };
                        if nd(v).tag == LAM {
                            return self.e_go_beta(n, v, p, 0);
                        }
                    }
                }
                let p0 = self.en.ptop as usize;
                let (mut x, mut k) = (n, p0);
                loop {
                    let y = nd(x);
                    if y.tag != APP || y.bound_by(d) {
                        break;
                    }
                    self.en.pool[k] = y.b;
                    k += 1;
                    x = y.a;
                }
                self.en.ptop = k as u32;
                let mut v = self.e_sub_ctx(x, p, d);
                while k > p0 {
                    k -= 1;
                    let b = unsafe { *self.en.pool.get_unchecked(k) };
                    let w = self.e_sub_ctx(b, p, d);
                    v = self.mk_app(v, w);
                }
                self.en.ptop = p0 as u32;
                v
            }
            LAM | PI => {
                let f = self.e_sub_ctx(r.a, p, d);
                let x = self.e_sub_ctx(r.b, p, d + 1);
                self.ex.mk(r.tag, f, x, 0, false)
            }
            _ => self.e_parts(n, r, p, 0, d),
        }
    }
    /// The node made anew from its parts.
    #[inline(always)]
    fn e_parts(&mut self, n: u32, r: &Rec, p: *const u32, ls: u32, d: u32) -> u32 {
        match r.tag {
            APP => {
                // down the spine to a part that stays, then up again
                let p0 = self.en.ptop as usize;
                let mut x = n;
                let mut k = p0;
                loop {
                    let y = nd(x);
                    if y.tag != APP || y.bound_by(d) && (ls == 0 || y.flags & F_LP == 0) {
                        break;
                    }
                    self.en.pool[k] = y.b;
                    k += 1;
                    x = y.a;
                }
                self.en.ptop = k as u32;
                let mut v = self.e_sub(x, p, ls, d);
                while k > p0 {
                    k -= 1;
                    let b = unsafe { *self.en.pool.get_unchecked(k) };
                    let w = self.e_sub(b, p, ls, d);
                    v = self.mk_app(v, w);
                }
                self.en.ptop = p0 as u32;
                v
            }
            LAM | PI => {
                let f = self.e_sub(r.a, p, ls, d);
                let x = self.e_sub(r.b, p, ls, d + 1);
                self.ex.mk(r.tag, f, x, 0, false)
            }
            LET => {
                let f = self.e_sub(r.a, p, ls, d);
                let v = self.e_sub(r.b, p, ls, d);
                let x = self.e_sub(r.c, p, ls, d + 1);
                self.mk_let(f, v, x)
            }
            PROJ => {
                let x = self.e_sub(r.c, p, ls, d);
                self.e_proj(r.a, r.b, x)
            }
            _ => n,
        }
    }
    /// What the variables of a node stand for, where more than four are read: eight slots at a time from the lowest one
    /// on, or, for a node with a range over 64, those of the mask, and from 63 on all up to its range. The slots are
    /// built.
    #[inline(never)]
    fn e_big_key_eq(&self, o: u32, r: &Rec, d: u32, p: *const u32) -> bool {
        unsafe {
            let mut q = self.en.kp.as_ptr().add(o as usize);
            let mut m = r.mask >> d;
            if r.range as u32 <= crate::heap::MASK_BITS {
                let mut s = m.trailing_zeros();
                while s < 64 && m >> s != 0 {
                    let x = _mm256_xor_si256(lanes8(p, m, s), _mm256_loadu_si256(q as *const __m256i));
                    if _mm256_testz_si256(x, x) == 0 {
                        return false;
                    }
                    q = q.add(8);
                    s += 8;
                }
                return true;
            }
            while m != 0 {
                if *q != *p.sub(m.trailing_zeros() as usize) {
                    return false;
                }
                q = q.add(1);
                m &= m - 1;
            }
            for i in d.max(crate::heap::MASK_BITS - 1)..r.extent() {
                if *q != *p.sub((i - d) as usize) {
                    return false;
                }
                q = q.add(1);
            }
            true
        }
    }
    #[inline(never)]
    fn e_big_key(&mut self, r: &Rec, d: u32, p: *const u32) -> u32 {
        if self.en.kp.len() + 80 + r.extent() as usize > KPMAX {
            self.en.kp.clear();
            clear_all(&mut self.en.im);
        }
        let o = self.en.kp.len();
        let mut m = r.mask >> d;
        if r.range as u32 <= crate::heap::MASK_BITS {
            let (mut s, mut k) = (m.trailing_zeros(), o);
            while s < 64 && m >> s != 0 {
                unsafe { _mm256_storeu_si256(self.en.kp.as_mut_ptr().add(k) as *mut __m256i, lanes8(p, m, s)) }
                k += 8;
                s += 8;
            }
            // at most eight times eight words: there is room for 80
            unsafe { self.en.kp.set_len(k) }
            return o as u32;
        }
        while m != 0 {
            let v = unsafe { *p.sub(m.trailing_zeros() as usize) };
            self.en.kp.push(v);
            m &= m - 1;
        }
        for i in d.max(crate::heap::MASK_BITS - 1)..r.extent() {
            let v = unsafe { *p.sub((i - d) as usize) };
            self.en.kp.push(v)
        }
        o as u32
    }
    /// The spine n with the lambda h at its head: the body is read with the arguments behind the environment, no lambda
    /// is built.
    fn e_go_redex(&mut self, n: u32, h: &Rec, p: *const u32, ls: u32) -> u32 {
        let k = nargs(n);
        let p0 = self.en.ptop as usize;
        let have = h.extent() as usize;
        let (mut b, mut j) = (h.b, 1);
        while j < k && nd(b).tag == LAM {
            b = nd(b).b;
            j += 1
        }
        // [what the lambda reads, the j arguments it takes, the others]
        self.en.ptop += (have + k) as u32;
        self.e_deep();
        for i in 0..have {
            self.en.pool[p0 + have - 1 - i] = unsafe { *p.sub(i) }
        }
        let mut x = n;
        for i in (0..k).rev() {
            let r = nd(x);
            let y = self.e_sub(r.b, p, ls, 0);
            self.en.pool[p0 + have + i] = y;
            x = r.a;
        }
        let v = self.e_inst(b, p0 as u32, (have + j) as u32, ls, 0);
        let y = if j < k { self.e_beta(v, (p0 + have + j) as u32, (k - j) as u32) } else { v };
        self.en.ptop = p0 as u32;
        y
    }
    /// The projection, or the field when x is a constructor application.
    pub(crate) fn e_proj(&mut self, s: u32, i: u32, x: u32) -> u32 {
        if let Some(y) = e_field(x, s, i) {
            return y;
        }
        self.mk_proj(s, i, x)
    }
    /// The spine n with the lambda v at its head, arguments read in the environment.
    fn e_go_beta(&mut self, n: u32, v: u32, p: *const u32, ls: u32) -> u32 {
        let k = nargs(n);
        let p0 = self.en.ptop;
        self.en.ptop += k as u32;
        let mut x = n;
        for i in (0..k).rev() {
            let r = nd(x);
            let y = self.e_sub(r.b, p, ls, 0);
            self.en.pool[p0 as usize + i] = y;
            x = r.a;
        }
        let y = self.e_beta(v, p0, k as u32);
        self.en.ptop = p0;
        y
    }
    /// v applied to the k nodes at pool[p..p + k] (the top of the pool).
    pub(crate) fn e_beta(&mut self, mut v: u32, mut p: u32, mut k: u32) -> u32 {
        while k > 0 && nd(v).tag == LAM {
            let mut j = 0;
            let mut b = v;
            while j < k && nd(b).tag == LAM {
                b = nd(b).b;
                j += 1
            }
            // the environment is pool[p .. p + j], first argument first: variable 0 is the last
            v = self.e_inst_c(b, p, j, 0);
            p += j;
            k -= j;
        }
        for i in 0..k {
            let x = self.en.pool[(p + i) as usize];
            v = self.mk_app(v, x)
        }
        v
    }
    #[inline(always)]
    pub(crate) fn e_push_pool(&mut self, v: u32) {
        let t = self.en.ptop as usize;
        self.en.pool[t] = v;
        self.en.ptop += 1
    }
    /// The `len` words of the pool from `off` on once more at its top: their new place. Eight at a time, so up to seven
    /// behind the top are written, too, which are nobody's (the test builds put what is no node there).
    #[inline(always)]
    pub(crate) fn e_pool_again(&mut self, off: u32, len: u32) -> u32 {
        use std::arch::x86_64::*;
        let p = self.en.ptop;
        if p as usize + len as usize + 8 > self.en.pool.len() {
            limit("too many arguments")
        }
        #[cfg(any(audit, tiny))]
        {
            if off + len > p {
                limit("AUDIT: arguments are copied over themselves")
            }
            self.en.pool[(p + len) as usize..][..8].fill(u32::MAX - 3)
        }
        let at = self.en.pool.as_mut_ptr();
        for i in (0..len).step_by(8) {
            unsafe { _mm256_storeu_si256(at.add((p + i) as usize) as *mut __m256i, _mm256_loadu_si256(at.add((off + i) as usize) as *const __m256i)) }
        }
        self.en.ptop += len;
        p
    }
    /// f applied to one node, beta-reduced.
    pub(crate) fn e_apply(&mut self, f: u32, x: u32) -> u32 {
        if nd(f).tag != LAM {
            return self.mk_app(f, x);
        }
        let p = self.en.ptop;
        self.e_push_pool(x);
        let r = self.e_beta(f, p, 1);
        self.en.ptop = p;
        r
    }
    /// The body of a binder with x for its variable.
    pub(crate) fn e_inst1(&mut self, body: u32, x: u32) -> u32 {
        if nd(body).range == 0 {
            return body;
        }
        let p = self.en.ptop;
        self.e_push_pool(x);
        let r = self.e_inst_c(body, p, 1, 0);
        self.en.ptop = p;
        r
    }
    /// Cell c becomes the loose variable d.
    pub(crate) fn e_abs(&mut self, n: u32, c: u32, d: u32) -> u32 {
        let r = nd(n);
        if n == c {
            return self.mk_bvar(d);
        }
        if r.cell < nd(c).cell {
            return n;
        }
        if r.tag == CELL {
            return n;
        }
        self.e_deep();
        let slot = unsafe { _mm_crc32_u64(_mm_crc32_u64(d as u64, n as u64), c as u64) } as usize & ((1 << IMB) - 1);
        let e = self.en.im[slot];
        if e.n == n && e.dls == d && e.kind == 1 && e.e[0] == c {
            return e.r;
        }
        let y = match r.tag {
            APP => {
                let f = self.e_abs(r.a, c, d);
                let x = self.e_abs(r.b, c, d);
                self.mk_app(f, x)
            }
            LAM | PI => {
                let f = self.e_abs(r.a, c, d);
                let x = self.e_abs(r.b, c, d + 1);
                self.ex.mk(r.tag, f, x, 0, false)
            }
            LET => {
                let f = self.e_abs(r.a, c, d);
                let v = self.e_abs(r.b, c, d);
                let x = self.e_abs(r.c, c, d + 1);
                self.mk_let(f, v, x)
            }
            PROJ => {
                let x = self.e_abs(r.c, c, d);
                self.mk_proj(r.a, r.b, x)
            }
            _ => n,
        };
        self.en.im[slot] = IMemo { n, dls: d, e: [c, 0, 0, 0], r: y, kind: 1 };
        y
    }

    // ------------------------------------------------------------------------------------------ closures
    /// The node of context variable i, made when it is first asked for: its cell, or the value of a `let`.
    #[inline(always)]
    pub(crate) fn e_cell(&mut self, i: u32) -> u32 {
        // three tables of DEPTH words, and a position in the context is under DEPTH
        unsafe {
            if *self.en.cid.get_unchecked(i as usize) == *self.cl.chain.get_unchecked(i as usize) {
                return *self.en.pool.get_unchecked(i as usize);
            }
        }
        self.e_cell_new(i)
    }
    #[inline(never)]
    fn e_cell_new(&mut self, i: u32) -> u32 {
        let id = self.cl.chain[i as usize];
        let c = self.cl.cells[id as usize];
        let n = if c.node != 0 {
            c.node
        } else {
            self.e_deep();
            let t = self.e_force(Cl { n: if c.val != 0 { c.val } else { c.dom }, e: ctx_env(i as usize), k: 0 });
            let x = if c.val != 0 {
                t
            } else {
                let k = self.e_serial(id, i as usize)[1];
                self.mk_cell(t, k, 0)
            };
            self.cl.cells[id as usize].node = x;
            x
        };
        self.en.pool[i as usize] = n;
        self.en.cid[i as usize] = id;
        n
    }
    #[inline(always)]
    fn e_sync(&mut self, i: u32) {
        if unsafe { *self.en.cid.get_unchecked(i as usize) != *self.cl.chain.get_unchecked(i as usize) } {
            self.e_cell(i);
        }
    }
    /// Audit build: y is made again, which reads the nodes of n's variables in `pool`.
    #[cfg(audit)]
    #[inline(never)]
    pub(crate) fn e_ctx_known_again(&mut self, n: u32, len: u32, y: u32) {
        self.unfilled(|k| {
            k.e_ctx_sync(nd(n), len);
            let p = unsafe { k.en.pool.as_ptr().add(len as usize - 1) };
            k.e_hit("the memo of the context, asked first", y, |k| k.e_ctx_new(n, p, 0));
        })
    }
    /// Audit build: f asks what the normal build does not ask, and may put the context's nodes into `pool` for it. What
    /// stood there comes back, so that somebody who reads `pool` and forgot to put his nodes there first finds in both
    /// builds the same (`l_ctx_filled` says so).
    #[cfg(audit)]
    pub(crate) fn unfilled<T>(&mut self, f: impl FnOnce(&mut Kernel) -> T) -> T {
        // were the engine's nodes dropped, `cid` is emptied now and not by f: else the old names would come back
        self.e_era();
        let l = self.cl.chain.len();
        let had = (self.en.pool[..l].to_vec(), self.en.cid[..l].to_vec());
        let r = f(self);
        self.en.pool[..l].copy_from_slice(&had.0);
        self.en.cid[..l].copy_from_slice(&had.1);
        r
    }
    /// The nodes of the variables r reads in the first `len` cells of the context go into `pool`.
    #[inline(always)]
    fn e_ctx_sync(&mut self, r: &Rec, len: u32) {
        let mut m = r.mask;
        while m != 0 {
            let i = m.trailing_zeros();
            m &= m - 1;
            if i < len {
                self.e_sync(len - 1 - i)
            }
        }
        if r.extent() > len { limit("context shorter than the expression range") }
        for j in crate::heap::MASK_BITS..r.extent() {
            self.e_sync(len - 1 - j)
        }
    }
    /// The node a closure stands for; local variables become cells.
    #[inline(always)]
    pub(crate) fn e_force(&mut self, x: Cl) -> u32 {
        if x.k != 0 {
            return self.f_local(x);
        }
        if is_ctx(x.e) {
            // a closed node stands for itself: the context has no levels to put in (`first_envs`). Node 0, a variable of
            // the context, is closed too and goes on
            if nd(x.n).range == 0 {
                return if x.n != 0 { x.n } else { self.e_cell(x.e) };
            }
            return self.f_ctx(x.n, ctx_len(x.e));
        }
        self.f_pool(x.n, x.e)
    }
    /// An open node read in the first cells of the context, which the memo of the context does not know (`e_force`).
    /// What `e_norm` does for it: a variable, or a variable at the head of a spine that stands for the value of a `let`,
    /// goes the common way.
    #[inline(never)]
    pub(crate) fn e_force_ctx(&mut self, x: Cl) -> u32 {
        let (r, len) = (nd(x.n), ctx_len(x.e));
        let h = nd(r.head);
        if h.tag == BVAR && (r.tag == BVAR || r.tag == APP && slot(len - 1 - h.a)[0] != 0) {
            return self.e_force_new(x);
        }
        self.e_ctx_sync(r, len);
        let p = unsafe { self.en.pool.as_ptr().add(len as usize - 1) };
        self.l_ctx(x.n, p)
    }
    #[inline(never)]
    pub(crate) fn e_force_new(&mut self, x: Cl) -> u32 {
        let x = self.e_norm(x);
        if x.n == 0 {
            return self.e_cell(x.e);
        }
        let r = nd(x.n);
        if x.e == 0 && r.range == 0 {
            return x.n;
        }
        if r.tag == BVAR {
            let i = self.en.ln as u32 - 1 - r.a;
            return self.e_local(i as usize);
        }
        let e = *env(x.e);
        let p0 = self.en.ptop;
        if is_ctx(x.e) && x.k == 0 && e.len > 0 {
            self.e_ctx_sync(r, e.len);
            let p = unsafe { self.en.pool.as_ptr().add(e.len as usize - 1) };
            return self.l_ctx(x.n, p);
        }
        self.e_deep();
        let len = r.extent().max(1);
        if len as usize > DEPTH { limit("too many open binders") }
        self.en.ptop += len;
        if r.range as u32 <= crate::heap::MASK_BITS {
            let mut m = r.mask;
            while m != 0 {
                let i = m.trailing_zeros();
                m &= m - 1;
                self.e_force_var(i, x, e, p0, len)
            }
        } else {
            for i in 0..len {
                self.e_force_var(i, x, e, p0, len)
            }
        }
        let y = self.e_inst_c(x.n, p0, len, e.ls);
        self.en.ptop = p0;
        y
    }
    /// The node of slot j.
    #[inline(always)]
    pub(crate) fn e_force_slot(&mut self, j: u32) -> u32 {
        let [n, en] = *slot(j);
        if n == 0 {
            self.e_cell(en)
        } else if en == 0 {
            n
        } else {
            let c = Cl { n, e: en, k: 0 };
            // the walk goes on comparing its own environments by their words: a node of the engine there would hide
            // that two are one
            if j < self.en.own {
                if is_ctx(en) {
                    self.e_force(c)
                } else {
                    self.e_force_own(c)
                }
            } else {
                let v = self.e_force(c);
                *slot(j) = [v, 0];
                v
            }
        }
    }
    #[inline(always)]
    fn e_force_var(&mut self, i: u32, x: Cl, e: Env, p0: u32, len: u32) {
        let v = if i < x.k {
            let j = self.en.ln as u32 - 1 - i;
            self.e_local(j as usize)
        } else {
            // a bit of a wide mask may stand for no variable
            if i - x.k >= e.len {
                return;
            }
            self.e_force_slot(e.off + e.len - 1 - (i - x.k))
        };
        // `e_deep` was asked: over `PMAX` there is room for more variables than a node can have
        unsafe { *self.en.pool.get_unchecked_mut((p0 + len - 1 - i) as usize) = v };
    }
    /// A closure in a slot of the walk, whose slots keep no answer. Environments that share others are reached on many
    /// ways: thirty with two slots each, one below the other, on 2^30. So from the `OWN`th such closure of one question
    /// on each is built once. The key is the whole closure. It has no local binders, and the environments the walk made
    /// do not change while the engine works on its question; when the question is over their numbers may be given to
    /// others, and the map is emptied (`e_begin`). No budget is asked on the way, so nothing here was made while a
    /// limit was hit (condition 43).
    #[inline(always)]
    fn e_force_own(&mut self, c: Cl) -> u32 {
        self.en.owned += 1;
        if self.en.owned <= OWN {
            return self.e_force(c);
        }
        self.e_force_once(c)
    }
    #[inline(never)]
    fn e_force_once(&mut self, c: Cl) -> u32 {
        if let Some(&y) = self.en.once.get(&(c.n, c.e)) {
            self.e_hit("the memo of the walk's closures", y, |k| k.e_force(c));
            return y;
        }
        let y = self.e_force(c);
        self.en.once.insert((c.n, c.e), y);
        y
    }
    /// The shape of a context variable's type (over 1; 1: a `let`, or no shape), its number, the first number no
    /// variable up to it has. A variable is named by its type and by how many variables before it have a type of the
    /// same shape (R6), so that a lemma meets the same nodes under another context. Two variables of one context never
    /// share type and number: equal types have equal shapes, so the later one counts the earlier; and from the first
    /// `let` or type without a shape on the number is the position, which is over every count before it. Two shapes
    /// that share a number only count too many.
    /// The cell `id` stands at place i of the context: below it in `chain` stand the cells below it.
    #[inline(always)]
    pub(crate) fn e_serial(&mut self, id: u32, i: usize) -> [u32; 3] {
        if self.en.ser.get(id as usize).is_none_or(|s| s[0] == 0) {
            self.e_serial_slow(id, i)
        }
        self.en.ser[id as usize]
    }
    #[inline(never)]
    fn e_serial_slow(&mut self, id: u32, i: usize) {
        // a cell is made after those below it, so its number is the greatest that is asked here
        if self.en.ser.len() <= id as usize {
            self.e_serial_room()
        }
        let (chain, ser) = (CHAIN_AT as *const u32, self.en.ser.as_mut_ptr());
        // SAFETY: i is a place of the context, all cells up to it have numbers up to `id`, and `ser` is longer
        unsafe {
            // the cells below that have no number yet, the lowest first
            let (mut j, mut shape, mut most) = (i, 2, 0);
            while j > 0 {
                let s = ser.add(*chain.add(j - 1) as usize);
                if (*s)[0] != 0 {
                    (shape, most) = ((*s)[0], (*s)[2]);
                    break;
                }
                j -= 1
            }
            while j <= i {
                let x = *chain.add(j);
                // without a shape the number is the place; else the nearest variable of this shape has counted those
                // before it
                let mut k = j as u32;
                if shape != 1 {
                    shape = e_shape_of(x);
                    if shape != 1 {
                        k = same_shape(chain, ser, j, shape)
                    }
                }
                #[cfg(audit)]
                if asks!(self) {
                    let (mut t, mut u, mut all) = (0, self.cl.cells[x as usize].next, 0);
                    while u != 0 {
                        t += (self.en.ser[u as usize][0] == shape) as u32;
                        all += 1;
                        u = self.cl.cells[u as usize].next
                    }
                    if all as usize != j || k != if shape == 1 { all } else { t } {
                        limit("AUDIT: the number of a variable")
                    }
                }
                most = most.max(k + 1);
                *ser.add(x as usize) = [shape, k, most];
                j += 1
            }
        }
    }
    #[cold]
    #[inline(never)]
    fn e_serial_room(&mut self) {
        let (v, n) = (&mut self.en.ser, self.cl.cells.len() * 2);
        longer(v, n)
    }
    /// The cell of local binder i of the comparison (absolute position in `locs`).
    pub(crate) fn e_local(&mut self, i: usize) -> u32 {
        let (d, c) = self.en.locs[i];
        if c != 0 {
            return c;
        }
        crate::tables::deep();
        // the domain was met when i binders were open
        let saved = std::mem::replace(&mut self.en.ln, i);
        let t = self.e_force(d);
        self.en.ln = saved;
        let c = self.mk_cell(t, self.en.lbase + (i - self.en.lf) as u32, 0);
        self.en.locs[i].1 = c;
        c
    }
}
/// The shape of the type of cell x. 1: a `let`, or a type without a shape.
/// SAFETY: x is a cell of the context.
#[inline(always)]
unsafe fn e_shape_of(x: u32) -> u32 {
    let c = &*(CELLS_AT as *const Cell).add(x as usize);
    if c.val != 0 {
        return 1;
    }
    let r = nd(c.dom);
    // the node at the head: the type itself when it is no application
    let h = nd(r.head);
    let (n, a, b) = if h.tag == CONST {
        (3 + nargs(c.dom) as u32, h.a, h.b)
    } else if h.tag == BVAR {
        // a variable at the head: were it a `let`, everything after that `let` would have no shape
        (3 + nargs(c.dom) as u32, u32::MAX, 0)
    } else if r.tag == PI {
        (2, 0, 0)
    } else if r.tag == SORT {
        (1, r.a, 0)
    } else {
        return 1;
    };
    _mm_crc32_u32(_mm_crc32_u64(7, a as u64 | (b as u64) << 32) as u32, n) | 2
}
/// How many of the cells at the places below j have this shape (over 1): one more than the nearest of them has counted,
/// which is looked for eight places at a time.
/// SAFETY: `ser` has an entry for each cell below j. The 64 bytes in front of the chain belong to its table, but what
/// stands there is no cell: these lanes are not gathered.
#[inline(always)]
unsafe fn same_shape(chain: *const u32, ser: *const [u32; 3], j: usize, shape: u32) -> u32 {
    let (want, mut at) = (_mm256_set1_epi32(shape as i32), j as i32);
    while at > 0 {
        at -= 8;
        let ids = _mm256_loadu_si256(chain.offset(at as isize) as *const __m256i);
        let words = _mm256_add_epi32(ids, _mm256_add_epi32(ids, ids));
        let there = if at >= 0 {
            _mm256_set1_epi32(-1)
        } else {
            _mm256_cmpgt_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(-at - 1))
        };
        let got = _mm256_mask_i32gather_epi32::<4>(_mm256_setzero_si256(), ser as *const i32, words, there);
        let hits = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(got, want))) as u32;
        if hits != 0 {
            let y = *chain.offset(at as isize + 31 - hits.leading_zeros() as isize);
            return (*ser.add(y as usize))[1] + 1;
        }
    }
    0
}
// a cell's entry is three words, and its place in words has no sign
const _: () = assert!(std::mem::size_of::<[u32; 3]>() == 12 && CELLS_MAX * 3 < 1 << 31);
/// Field i when x is an application of a constructor of s to all its arguments.
#[inline(always)]
pub(crate) fn e_field(x: u32, s: u32, i: u32) -> Option<u32> {
    let r = nd(x);
    if r.tag != APP {
        return None;
    }
    let h = nd(r.head);
    if h.tag != CONST {
        return None;
    }
    let c = inf(h.a);
    if c.kind != K_CTOR || c.ind != s || i >= c.nf as u32 {
        return None;
    }
    let k = nargs(x);
    if k != c.np as usize + c.nf as usize {
        return None;
    }
    Some(e_arg(x, k, c.np as usize + i as usize))
}
/// Argument number i of a spine of k arguments.
#[inline(always)]
pub(crate) fn e_arg(n: u32, k: usize, i: usize) -> u32 {
    let mut x = n;
    for _ in 0..k - 1 - i {
        x = nd(x).a
    }
    nd(x).b
}
