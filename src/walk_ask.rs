//! Questions of the walk met again: "are x and y equal", two closures of the present context, answered with yes before
//! in this run. `question` and `alike` are the plain version; `lke_ask` does both at once in machine code and is held to
//! the plain version word for word (`--cfg ask_both`). The audit build runs both and looks at each key
//! (`audit_question`).
use crate::clo::*;
use crate::heap::*;
use crate::kernel::*;
use std::arch::x86_64::*;
use std::mem::offset_of;
use std::ptr::addr_of_mut;

impl Kernel {
    /// Writes the question "are x and y equal", two closures of the present context, into `key`: equal words are the
    /// same question, whatever the context is. Null: too long, or an environment in an environment; else the one place
    /// where the question can stand in the table.
    ///
    /// A closure read in the context is written as it is: its node and the environment, `ctx_env` of so many first
    /// cells, or the position of a variable. A closure in an environment is written as its node, the levels the
    /// environment puts in, and those of its slots that the node reads, one word each, which are such closures again.
    /// What the positions stand for is said by one cell for all: that of the highest position read. A cell is interned
    /// with the cell below it, so it says what is at every position below and how deep it lies.
    #[inline(always)]
    #[allow(dead_code)]
    pub(super) unsafe fn question(&self, x: u64, y: u64, key: &mut Key) -> *mut Asked {
        let mut q = Asking { n: HEAD, h: 0, nodes: 0, top: 0, len: self.cl.chain.len() as u32 };
        let (mut a, mut b) = (0, 0);
        if !q.half(x, key, &mut a) || !q.half(y, key, &mut b) {
            return std::ptr::null_mut();
        }
        // the engine's nodes keep their numbers for one era; those of the file have lower numbers
        let era = if q.nodes >= E0 { self.ex.era } else { 0 };
        if era >= ERAS || q.top > q.len {
            return std::ptr::null_mut();
        }
        // position `top` - 1; the word in front of the chain (`NO_CELL`) where no variable is read
        let cell = *self.cl.chain.as_ptr().wrapping_add(q.top as usize).wrapping_sub(1);
        // the kinds of the two words beside the nodes are the lowest bits of a and b
        let c = word_of(cell, era << 7 | (a as u32 & 1) << 5 | (b as u32 & 1) << 6 | q.n as u32);
        let (a, b) = (word_of(x as u32, (a >> 1) as u32), word_of(y as u32, (b >> 1) as u32));
        key.put(0, a);
        key.put(1, b);
        key.put(2, c);
        // the rest of the last four words
        (key.0.as_mut_ptr().add(q.n) as *mut __m256i).write_unaligned(_mm256_setzero_si256());
        let h = _mm_crc32_u64(_mm_crc32_u64(_mm_crc32_u64(q.h, a), b), c);
        (addr_of_mut!(ASKED) as *mut Asked).add(h as usize & (PLACES - 1))
    }
}

/// A question that is being written: words so far, their hash, all nodes named or-ed together, the highest position
/// read + 1 (0: none), the length of the context.
struct Asking {
    n: usize,
    h: u64,
    nodes: u32,
    top: u32,
    len: u32,
}
impl Asking {
    /// One side. `beside`: what stands beside its node, twice; + 1 if it is read in an environment.
    #[inline(always)]
    unsafe fn half(&mut self, x: u64, key: &mut Key, beside: &mut u64) -> bool {
        let e = (x >> 32) as u32;
        if is_ctx(e) || x as u32 == 0 || e == 0 {
            let Some(v) = self.word(x) else { return false };
            *beside = v >> 32 << 1;
            return true;
        }
        let r = nd(x as u32);
        let mut m = r.mask;
        if r.flags & F_WIDE != 0 || self.n + m.count_ones() as usize > WORDS {
            return false;
        }
        self.nodes |= x as u32;
        let v = env(e);
        // not wide: the range is at most 64 and the mask exact, so each bit is a variable of x's node; a closure's
        // environment has them all
        #[cfg(audit)]
        if r.extent() > v.len {
            limit("AUDIT: a variable outside its environment")
        }
        *beside = if r.flags & F_LP != 0 { (v.ls as u64) << 1 | 1 } else { 1 };
        let last = (SLOTS as *const u64).wrapping_add((v.off + v.len) as usize).wrapping_sub(1);
        while m != 0 {
            let Some(v) = self.word(*last.wrapping_sub(m.trailing_zeros() as usize)) else { return false };
            m &= m - 1;
            // there is room for all of them
            key.put(self.n, v);
            self.h = _mm_crc32_u64(self.h, v);
            self.n += 1;
        }
        true
    }
    /// A slot: (0, a variable's position), (closed node, 0) or (open node, the first cells of the context it is read
    /// in). None: a node read in an environment.
    /// (0, a position) is always the variable of a lambda or a function type, because `Clos::push` writes a `let`'s
    /// variable as the closure of its value. As a side it is a type and equal to itself only; in a slot its type is
    /// fixed by the term around it.
    #[inline(always)]
    unsafe fn word(&mut self, v: u64) -> Option<u64> {
        let (n, e) = (v as u32, (v >> 32) as u32);
        let p = if n == 0 {
            e
        } else {
            let r = nd(n);
            self.nodes |= n;
            // (the machine code asks the mask: a closed node has mask 0 and no other has)
            if r.range == 0 {
                return if r.flags & F_LP != 0 && env(e).ls != 0 { None } else { Some(n as u64) };
            }
            // the position of variable i among the first l cells; any other environment has a higher number
            let l = ctx_len(e);
            if l > self.len {
                return None;
            }
            l.wrapping_sub(1 + r.mask.trailing_zeros())
        };
        // no variable (u32::MAX): larger than any length here, and asked at the end
        self.top = self.top.max(p.saturating_add(1));
        Some(v)
    }
}

/// A question: two nodes with a word each; the cell, the era, what kinds the two words are, and the length; then slots, a
/// node and what it is read in in each word; zeros up to a multiple of four words; what lies behind is not written and
/// not read.
const HEAD: usize = 3;
/// The era has 25 bits in a question: from here on one that names a node of the engine gets no key. `--cfg tiny`: every
/// file with a few declarations gets there.
const ERAS: u32 = if cfg!(tiny) { 8 } else { 1 << 25 };
pub(super) const WORDS: usize = 16;
/// Words compared at once.
pub(super) const STRIDE: usize = 4;
#[repr(C, align(32))]
pub(super) struct Key(pub(super) [std::mem::MaybeUninit<u64>; WORDS + STRIDE]);
impl Key {
    #[inline(always)]
    unsafe fn put(&mut self, i: usize, v: u64) {
        self.0.get_unchecked_mut(i).write(v);
    }
    /// Words in use, by the length in it.
    #[inline(always)]
    unsafe fn len(&self) -> usize {
        self.0[2].assume_init() as usize >> 32 & 31
    }
    #[cfg(any(audit, ask_both))]
    pub(super) fn words(&self) -> [u64; WORDS] {
        std::array::from_fn(|i| unsafe { self.0[i].assume_init() })
    }
}
const PLACES: usize = if cfg!(tiny) { 2 } else { 1 << 17 };
/// Questions of this run that were answered with yes; all zero: none (a question has a length).
#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub(super) struct Asked([u64; WORDS]);
static mut ASKED: [Asked; PLACES] = [Asked([0; WORDS]); PLACES];
/// The key of the question at a fixed address, 32-byte aligned: `equal_slow` is not entered again between the question
/// and `keep` (the walk's comparison, the engine and the plain rules call no function of the walk that asks; one
/// thread runs the checker), so one key serves every call. `--cfg audit` and `--cfg ask_both` use it too. Conditions
/// 1 to 4 (the words of the key, the cell, the refusals, the compare whole) are unchanged: the same words are written
/// to the same offsets, only the base is an address in the instruction instead of rcx.
pub(super) static mut KEY: Key = Key([const { std::mem::MaybeUninit::zeroed() }; WORDS + STRIDE]);
/// The key is the one that was asked: nobody wrote another question meanwhile. The audit build's judge does (it walks
/// terms of its own in between): there the key is put back.
#[cfg(any(audit, ask_both))]
pub(super) unsafe fn unchanged(asked: &[u64; WORDS]) {
    let now = &mut *addr_of_mut!(KEY);
    #[cfg(not(audit))]
    if now.words() != *asked {
        limit("AUDIT: a question was asked while another was open")
    }
    for (i, w) in asked.iter().enumerate() {
        now.0[i].write(*w);
    }
}
/// The test builds: was a question about nodes of the engine answered in this era? (`question`: its third word)
#[cfg(any(audit, tiny))]
#[allow(static_mut_refs)]
pub(super) fn asked_in(era: u32) -> bool {
    unsafe { ASKED.iter().any(|q| q.0[2] >> 39 == era as u64) }
}
/// All words in use are the same, the length among them.
#[inline(always)]
#[allow(dead_code)]
pub(super) unsafe fn alike(a: &Key, b: *const Asked) -> bool {
    let (a, b) = (a.0.as_ptr() as *const __m256i, b as *const __m256i);
    let same = |i: usize| {
        let d = _mm256_xor_si256(_mm256_load_si256(a.add(i)), _mm256_load_si256(b.add(i)));
        _mm256_testz_si256(d, d) != 0
    };
    if !same(0) {
        return false;
    }
    let n = *(a as *const u64).add(2) as usize >> 32 & 31;
    let mut i = 1;
    while i * STRIDE < n {
        if !same(i) {
            return false;
        }
        i += 1
    }
    true
}
/// The question was answered with yes. All four vectors of the key are kept, without a look at its length: the words
/// behind the last one in use, up to the end of its vector, are zero (the key writes them), and what lies in the vectors
/// behind that is never compared (`alike` stops at the length, which stands in the first vector).
#[inline(always)]
pub(super) unsafe fn keep(b: *mut Asked) {
    if b.is_null() {
        return;
    }
    let (a, b) = (addr_of_mut!(KEY) as *const __m256i, b as *mut __m256i);
    for i in 0..WORDS / STRIDE {
        _mm256_store_si256(b.add(i), _mm256_load_si256(a.add(i)))
    }
}
#[inline(always)]
fn word_of(n: u32, e: u32) -> u64 {
    n as u64 | (e as u64) << 32
}
pub(super) const YES: usize = 1;

const _: () = assert!(EU == 2 && NU == 4 && E0 == 1 << 31 && CHAIN_AT - SLOTS_AT < 1 << 31);
// the mask is read at the record itself, tag and flags as one number
const _: () = assert!(offset_of!(Rec, mask) == 0 && offset_of!(Rec, flags) == offset_of!(Rec, tag) + 1);
const _: () = assert!(std::mem::size_of::<Chain>() == 8 && WORDS == 16 && STRIDE == 4 && PLACES.is_power_of_two());

/// `question` and `alike`: 0: no key; `YES`: asked before; else the place for the key. Inlined into `equal_slow`:
/// the convention is the caller's, no register is saved here (the push and pop of the old `lke_ask` are gone; the
/// caller's frame already saves what it uses). rbx and rbp cannot be named in `asm!`: they are not touched (condition
/// 7: rbx and rbp as the caller had them; rdi and rdx are read only). rdi the kernel, r8 nodes, r11 slots (the
/// environments and the chain lie behind them), r9 words so far, r15 their hash, r10 the highest position read << 32,
/// + 1 where the word itself does not show it (0: none, or position 0 in a slot), rcx the masks of the open nodes read
/// in the whole context, or-ed together: the lowest bit of all is the highest position of all. The key lies at KEY, a
/// fixed address; behind its words, where nothing is compared, word 17 holds the whole context's environment (its high
/// half: which side is read in an environment) and word 18 the nodes named, or-ed together. rsi x, then the word in
/// work; rdx y; r12 variables still to read, r13 the slot of variable 0; rax, r14 free.
#[inline(always)]
pub(super) unsafe fn lke_ask(k: *mut Kernel, x: u64, y: u64) -> usize {
    let at: usize;
    std::arch::asm!(
        r"
# the open node eax of the word rsi in an environment other than the whole context: its environment must be one of the
# first cells of the context (condition 3); its highest position goes to r10 (condition 2).
.macro LKE_ASK_OPEN_OTHER
    shr r14d, 1
    dec r14d
    cmp r14, [rdi + {len}]
    ja 27f
    tzcnt rax, [r8 + rax*8]
    sub r14, rax
    dec r14
    shl r14, 32
    or r14, 1
    cmp r14, r10
    cmova r10, r14
.endm
.macro LKE_ASK_HALF w, w32, side
    mov eax, \w32
    # condition 3: a side in the context itself (or empty, or a variable) goes to .Lctx
    rorx r13, \w, 32
    cmp r13d, {ctx_last}
    jbe .Lask_ctx\@
    mov r13d, r13d
    # condition 3: a variable in another environment gives no key
    test eax, eax
    jz 27f
    # condition 3: F_WIDE gives no key
    test byte ptr [r8 + rax*8 + {o_flags}], {f_wide}
    jnz 27f
    mov r12, [r8 + rax*8]
    popcnt rsi, r12
    add rsi, r9
    # condition 3: more than 16 words gives no key
    cmp rsi, {words}
    ja 27f
    # condition 4: the nodes named; condition 1: which side is read in an environment
    or dword ptr [{key} + 144], eax
    or dword ptr [{key} + 140], 1 << \side
    # condition 1: the levels an environment puts in (`ls`) for a node with F_LP
    xor esi, esi
    test byte ptr [r8 + rax*8 + {o_flags}], {f_lp}
    cmovnz esi, dword ptr [r11 + r13*8 + {envs} + {o_ls}]
    shl rsi, 32
    or rsi, rax
    mov qword ptr [{key} + 8*\side], rsi
    mov r14d, [r11 + r13*8 + {envs} + {o_off}]
    add r14d, [r11 + r13*8 + {envs} + {o_len}]
    lea r13, [r11 + r14*8 - 8]
    test r12, r12
    jz .Lask_done\@
    .p2align 4
.Lask_slot\@:
    tzcnt rax, r12
    neg rax
    mov rsi, [r13 + rax*8]
    mov eax, esi
    test eax, eax
    jz .Lask_v\@
    # condition 4: the nodes named
    or dword ptr [{key} + 144], eax
    # closed: mask 0 (condition 3: a closed node's word has no environment; F_LP checks ls)
    cmp qword ptr [r8 + rax*8], 0
    je .Lask_closed\@
    # open node: in the whole context (condition 2: l = len, its highest position is len - 1 - tzcnt(mask))
    # its mask joins rcx, one tzcnt for all of them at the end
    rorx r14, rsi, 32
    cmp r14d, dword ptr [{key} + 136]
    jne .Lask_other\@
    or rcx, [r8 + rax*8]
.Lask_put\@:
    mov qword ptr [{key} + r9*8], rsi
    crc32 r15, rsi
    inc r9
    blsr r12, r12
    jnz .Lask_slot\@
    jmp .Lask_done\@
.Lask_other\@:
    LKE_ASK_OPEN_OTHER
    mov qword ptr [{key} + r9*8], rsi
    crc32 r15, rsi
    inc r9
    blsr r12, r12
    jnz .Lask_slot\@
    jmp .Lask_done\@
.Lask_v\@:
    # a variable: its position as it is, the highest wins (condition 2)
    cmp rsi, r10
    cmova r10, rsi
.Lask_put2\@:
    mov qword ptr [{key} + r9*8], rsi
    crc32 r15, rsi
    inc r9
    blsr r12, r12
    jnz .Lask_slot\@
    jmp .Lask_done\@
.Lask_closed\@:
    test byte ptr [r8 + rax*8 + {o_flags}], {f_lp}
    jnz .Lask_levels\@
    mov rsi, rax
.Lask_put3\@:
    mov qword ptr [{key} + r9*8], rsi
    crc32 r15, rsi
    inc r9
    blsr r12, r12
    jnz .Lask_slot\@
    jmp .Lask_done\@
.Lask_levels\@:
    shr rsi, 32
    cmp dword ptr [r11 + rsi*8 + {envs} + {o_ls}], 0
    jne 27f
    mov rsi, rax
    jmp .Lask_put3\@
    # read in the context itself, or closed, or a variable
.Lask_var\@:
    lea rax, [rsi + 1]
    cmp rax, r10
    cmova r10, rax
    jmp .Lask_side\@
.Lask_alone\@:
    mov rsi, rax
    jmp .Lask_side\@
.Lask_ctx_other\@:
    LKE_ASK_OPEN_OTHER
    jmp .Lask_side\@
.Lask_ctx\@:
.if \side
    mov rsi, \w
.endif
    test eax, eax
    jz .Lask_var\@
    or dword ptr [{key} + 144], eax
    cmp qword ptr [r8 + rax*8], 0
    je .Lask_alone\@
    rorx r14, rsi, 32
    cmp r14d, dword ptr [{key} + 136]
    jne .Lask_ctx_other\@
    or rcx, [r8 + rax*8]
.Lask_side\@:
    mov qword ptr [{key} + 8*\side], rsi
.Lask_done\@:
.endm
    movabs r8, {nodes}
    movabs r11, {slots}
    xor r15d, r15d
    xor ecx, ecx
    xor r10d, r10d
    mov r9d, {head}
    # word 18: the nodes named; word 17: ctx_env(len) and the sides
    mov qword ptr [{key} + 144], 0
    mov rax, [rdi + {len}]
    lea rax, [rax*2 + 2]
    mov qword ptr [{key} + 136], rax
    LKE_ASK_HALF rsi, esi, 0
    LKE_ASK_HALF rdx, edx, 1
    test r10, r10
    jz 20f
    shr r10, 32
    # condition 2: the highest position of the masks in rcx, one tzcnt for all of them
    tzcnt rax, rcx
    jc 21f
    mov r14d, dword ptr [{key} + 136]
    shr r14, 1
    sub r14, rax
    sub r14, 2
    cmp r14, r10
    cmova r10, r14
21:
    cmp r10, [rdi + {len}]
    jae 27f
    mov eax, [r11 + r10*4 + {chain}]
22:
    cmp dword ptr [{key} + 144], 0
    js 26f
    mov ecx, dword ptr [{key} + 140]
23:
    shl ecx, 5
    or ecx, r9d
    shl rcx, 32
    or rcx, rax
    mov qword ptr [{key} + 16], rcx
    vpxor xmm0, xmm0, xmm0
    vmovdqu ymmword ptr [{key} + r9*8], ymm0
    crc32 r15, qword ptr [{key}]
    crc32 r15, qword ptr [{key} + 8]
    crc32 r15, rcx
    and r15d, {places} - 1
    shl r15d, 7
    lea rax, [r15 + {asked}]
    vmovdqu ymm0, ymmword ptr [{key}]
    vpxor ymm0, ymm0, [rax]
    vptest ymm0, ymm0
    jnz 25f
    cmp r9d, 4
    jbe 24f
    shl r9d, 3
    mov r13d, 32
2:  vmovdqu ymm0, ymmword ptr [{key} + r13]
    vpxor ymm0, ymm0, [rax + r13]
    vptest ymm0, ymm0
    jnz 25f
    add r13d, 32
    cmp r13d, r9d
    jb 2b
    jmp 24f
    # no variable, or position 0 as the word 0 of a slot, or a mask at position 0 (condition 2)
20:
    test rcx, rcx
    jz 28f
    tzcnt rax, rcx
    mov r10d, dword ptr [{key} + 136]
    shr r10, 1
    sub r10, rax
    sub r10, 2
    jmp 21b
28:
    mov eax, [r11 + {chain} - 4]
    mov r13d, {head}
2:  cmp r13, r9
    jae 22b
    inc r13
    cmp qword ptr [{key} + r13*8 - 8], 0
    jne 2b
    jmp 21b
    # condition 4: a node of the engine is named
26:
    mov r13d, [rdi + {era}]
    cmp r13d, {eras}
    jae 27f
    mov ecx, dword ptr [{key} + 140]
    shl r13d, 2
    or ecx, r13d
    jmp 23b
27:
    xor eax, eax
    jmp 25f
24:
    mov eax, 1
25:
    vzeroupper
",
        len = const offset_of!(Kernel, cl) + offset_of!(Clos, chain),
        era = const offset_of!(Kernel, ex) + offset_of!(Exprs, era),
        ctx_last = const EU + DEPTH as u32 * EU,
        nodes = const BASE, slots = const SLOTS_AT,
        envs = const ENVS_AT - SLOTS_AT, chain = const CHAIN_AT - SLOTS_AT,
        o_flags = const offset_of!(Rec, flags),
        o_off = const offset_of!(Env, off), o_len = const offset_of!(Env, len), o_ls = const offset_of!(Env, ls),
        f_lp = const F_LP, f_wide = const F_WIDE, words = const WORDS, head = const HEAD, places = const PLACES,
        asked = sym ASKED, eras = const ERAS, key = sym KEY,
        in("rdi") k,
        inout("rsi") x => _,
        in("rdx") y,
        out("rax") at,
        out("rcx") _, out("r8") _, out("r9") _, out("r10") _, out("r11") _,
        out("r12") _, out("r13") _, out("r14") _, out("r15") _,
        // `vzeroupper` clears the upper half of every one of them
        out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm4") _, out("ymm5") _,
        out("ymm6") _, out("ymm7") _, out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
        out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
        options(nostack),
    );
    at
}
