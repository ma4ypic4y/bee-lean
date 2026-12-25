//! The comparison of walk_flow.rs in machine code: the same pairs in the same order, the same memory of pairs, the same
//! limits. It holds what is common, and gives every other pair to the plain version (`pair`, by `lke_w_pair`), which
//! begins it anew: nothing the machine code has found about it is used. So an answer of this file is one of these:
//! - an argument that is one term on both sides, or a proof (conditions 15 to 17, 56);
//! - two spines of the same constant with the same levels, as many arguments, fewer than `NARGS_64`: their arguments wait,
//!   or the pair was met before (55);
//! - "not known": other constants, other numbers of arguments, two forms that stay what they are, a table that is full.
//!
//! The loop stands here twice, from one macro: for a pair without local binders, proofs and a rest, and for the others.
//!
//! What is the same all the time, and why:
//! - Nothing of an environment but its number is kept past a call into Rust, except where its variable 0 lies (r9, r10):
//!   nobody who runs below a comparison changes a finished environment (walk_flow.rs, "During one comparison").
//! - **The round of the memory** stands in the key of a pair, and it changes in the middle of a comparison (`f_slots`
//!   forgets when its attempt fails). So a pair that is taken gets the round of that moment before its arguments are
//!   looked at, and so it does after each call into Rust: what is written with an old round would be found by a pair of
//!   the old round, that is, one that was never found equal.
//!
//! Registers: r8 nodes (the record of node n at r8 + 8 n), r11 slots (the environments lie behind), rdi constants, r14 the
//! first free item, r15 arguments left; rbx, rbp what is left of the two spines; r9, r10 the slot of variable 0 of x and
//! y, their local binders counted in (without binders: one-based indices instead of pointers);
//! ymm3 the pair in work with its counters, xmm1 the counters and the round; ymm-registers 0, 2, 4, rax,
//! rcx, rdx, rsi, r12, r13 free. In the loop with binders xmm5 holds what xmm1 holds in the other, and xmm1 is made anew
//! for each pair: a side that was a variable has passed no binder.
use super::*;
use crate::shape::LEAST;
use crate::clo::*;
use std::mem::{offset_of, size_of};

extern "C" {
    fn lke_w_first(k: *mut Kernel, x: u64, y: u64, kl: u64, t: u64) -> u32;
    fn lke_w_loop(k: *mut Kernel, sp: *mut Item, end: *mut Item) -> u32;
}
/// The trace of all pairs (`trace`), and the round it counts from: two runs of one comparison have two rounds.
#[no_mangle]
pub(super) static mut LKE_W_TRACED: u64 = 0;
#[no_mangle]
pub(super) static mut LKE_W_BASE: u64 = 0;
/// Where the substituted level lists are remembered, for the machine code.
#[no_mangle]
static mut LKE_W_LISTS: u64 = 0;
/// The level lists of two heads, remembered where the machine code found them the same number: 65536 entries of
/// (level list of head x, ls of x, level list of head y, ls of y), 16 bytes each; `tiny` has 4. The answer depends on
/// the level list of a head and the substitution of its environment, not on the head node: level lists are interned,
/// so one constant's occurrences share them, and the key is the same for all. Key 0 is empty and stands for two empty
/// lists, which are equal. Only nodes of the file (below 2^31) are written, and the answer stays true: level lists and
/// substitutions never change. The plain version never reads it, so it needs no second table in the audit build;
/// nothing is emptied when the engine's nodes are dropped (no node is in it).
const HEADS_BITS: u32 = if cfg!(tiny) { 2 } else { 16 };
const HEADS: usize = 1 << HEADS_BITS;
#[repr(C, align(16))]
struct Heads([[u64; 2]; HEADS]);
static mut LKE_W_HEADS: Heads = Heads([[0, 0]; HEADS]);
/// The gather mask of the key: lanes 1 and 3 (the two environments' level substitutions), the others masked off.
#[repr(C, align(16))]
struct HeadsMask([u32; 4]);
static HEADS_MASK: HeadsMask = HeadsMask([0, 0x8000_0000, 0, 0x8000_0000]);
#[repr(C, align(32))]
struct Wide([u64; 4]);
/// Counters, binders open in all, proofs, number of arguments: what sends a pair to the loop for the others.
static OTHERS: Wide = Wide([u64::MAX, 0, u64::MAX, REST]);
/// Proofs and the rest only: an item with neither goes to the loop without them (gen 2).
static PROOFS: Wide = Wide([0, 0, u64::MAX, REST]);
static MULT: u64 = 0x9E37_79B9_7F4A_7C15;
/// One binder more on both sides and in all; the round stays.
#[repr(C, align(16))]
struct Four([u32; 4]);
static BINDER: Four = Four([1, 1, 0, 1]);

impl Kernel {
    /// `f_meet` for the first pair of a comparison, and `flow`.
    #[inline(always)]
    pub(super) unsafe fn w_first(&mut self, x: u64, y: u64, kl: u64, t: u64) -> bool {
        LKE_W_LISTS = self.lv.lists_known() as u64;
        // `lke_w_first` saves rbx and rbp only: r12-r15 and the caller-saved registers are named here as clobbered
        let r: u32;
        std::arch::asm!(
            "call {f}",
            f = sym lke_w_first,
            in("rdi") self as *mut Kernel,
            in("rsi") x,
            in("rdx") y,
            in("rcx") kl,
            in("r8") t,
            lateout("eax") r,
            lateout("r12") _, lateout("r13") _, lateout("r14") _, lateout("r15") _,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm4") _, out("ymm5") _,
            clobber_abi("C"),
        );
        r != 0
    }
    /// `flow`: what waits above `end` is compared.
    #[inline(always)]
    pub(super) unsafe fn w_loop(&mut self, end: *mut Item) -> bool {
        let ok = lke_w_loop(self, sp!(), end) != 0;
        if ok {
            sp!() = end
        }
        ok
    }
}
/// The pair (x, y), looked up and counted: the plain version.
#[no_mangle]
#[inline(never)]
unsafe extern "C" fn lke_w_pair(k: *mut Kernel, x: u64, y: u64, kl: u64, t: u64, sp: *mut Item) -> *mut Item {
    let k = the_kernel(k);
    k.pair::<false>(BASE, x as u32, over(x), y as u32, over(y), kl, t, sp)
}
/// The pair (x, y) straight to the plain version's `f_slow`: what `pair` does when it has no answer of its own.
#[no_mangle]
#[inline(never)]
unsafe extern "C" fn lke_w_slow(x: u64, y: u64, kl: u64, t: u64, sp: *mut Item, k: *mut Kernel) -> bool {
    sp!() = sp;
    the_kernel(k).f_slow(x, y, kl, t)
}
/// The pair (x, y), counted, its variables not looked up: the plain version.
#[no_mangle]
#[inline(never)]
unsafe extern "C" fn lke_w_look(k: *mut Kernel, x: u64, y: u64, kl: u64, t: u64, sp: *mut Item) -> *mut Item {
    let k = the_kernel(k);
    let ((x, i), (y, j)) = (look2(x, over(kl), t), look2(y, kl as u32, t));
    if x == y && i == j {
        return sp;
    }
    k.pair::<false>(BASE, x as u32, over(x), y as u32, over(y), (i as u64) << 32 | j as u64, t, sp)
}
/// The arguments xn and yn of the pair c, one of them a variable whose slot holds a variable again.
#[no_mangle]
#[inline(never)]
unsafe extern "C" fn lke_w_again(k: *mut Kernel, c: *const Item, xn: u32, yn: u32, sp: *mut Item) -> *mut Item {
    let (k, c) = (the_kernel(k), *c);
    let (x, i) = look2(with(c.x, xn), over(c.kl), c.t);
    let (y, j) = look2(with(c.y, yn), c.kl as u32, c.t);
    if x == y && i == j || x as u32 == y as u32 && x as u32 != 0 && facts(x as u32) & OPEN == 0 {
        return sp;
    }
    k.pair::<true>(BASE, x as u32, over(x), y as u32, over(y), (i as u64) << 32 | j as u64, c.t, sp)
}
/// What is left of the two spines of the pair c, a and b, when all arguments that stand there are done with. c is
/// `FLOW.cur`, which the calls below write: it is copied first, here and in `lke_w_again`, and never a reference.
#[no_mangle]
#[inline(never)]
unsafe extern "C" fn lke_w_rest(k: *mut Kernel, c: *const Item, a: u32, b: u32, sp: *mut Item) -> *mut Item {
    let (k, c) = (the_kernel(k), *c);
    sp!() = sp;
    if k.f_part(with(c.x, a), with(c.y, b), c.kl, c.t) {
        sp!()
    } else {
        null_mut()
    }
}
const W_PAIRS: usize = offset_of!(Walk, pairs);
const _: () = assert!(size_of::<Item>() == 48 && offset_of!(Item, x) == 0 && offset_of!(Item, y) == 8);
const _: () = assert!(offset_of!(Item, kl) == 16 && offset_of!(Item, t) == 24 && offset_of!(Item, proofs) == 32);
const _: () = assert!(offset_of!(Item, n) == 40 && REST == 1 << 32 && size_of::<Info>() == 64 && EU == 2 && NU == 4);
const _: () = assert!(offset_of!((u64, u32), 0) == 0 && offset_of!((u64, u32), 1) == 8 && size_of::<(u64, u32)>() == 16);
const _: () = assert!(size_of::<[u64; 2]>() == 16 && WAIT <= STACK);
const _: () = assert!(NARGS_64.is_power_of_two() && LET < 32 && CELL < 32);
// the engine's nodes are the ids with the highest bit; the words of `SH` lie by id, as the memos do
const _: () = assert!(E0 == 1 << 31 && size_of::<u32>() == NU as usize);

// the frame: 0 the pair in work (x, y, counters, binders), only for the loop with binders, 32 its proofs (the bit of the argument next in work on top),
// 40 the number of arguments with REST, 48 `end`, 56 the kernel, 64 and 72 r9 and r10 while Rust runs, 80 where to go
// on after a pair of binders, 96 and 112 that pair, 136 to 203 the step of LKE_W_BETA_SIDE, 208 to 263 the small stack of
// LKE_W_CLOPEN
std::arch::global_asm!(r"
.macro LKE_W_SAME
    movabs r8, {nodes}
    movabs r11, {slots}
    movabs rdi, {infos}
.endm
# after a call: r14 is the new top, 0: not known to be equal. Registers of the pair in work, with the round of now
.macro LKE_W_BACK gen
    test rax, rax
    jz .Lw_no
    mov r14, rax
    LKE_W_SAME
    mov r9, [rsp + 64]
    mov r10, [rsp + 72]
    vmovdqu ymm3, [rip + {flow} + {cur}]
.if \gen
    vextracti128 xmm5, ymm3, 1
    vpinsrd xmm5, xmm5, dword ptr [rip + {walk} + {round}], 2
.else
    vextracti128 xmm1, ymm3, 1
    vpinsrd xmm1, xmm1, dword ptr [rip + {walk} + {round}], 2
.endif
.endm
# before a call: the pair in work (ymm3), for `below` (walk_eq.rs)
.macro LKE_W_LEAVE
    vmovdqu [rip + {flow} + {cur}], ymm3
    mov [rsp + 64], r9
    mov [rsp + 72], r10
    mov rdi, [rsp + 56]
    vzeroupper
.endm
# the level list \list of the constant whose record begins at r8 + 8 \c, read in the environment that lies in dword \env
# of xmm0; rdx is used. Not in the memory: the plain version
.macro LKE_W_LIST list list32 c env slow
    test byte ptr [r8 + \c*8 + {o_flags}], {f_lp}
    jz 7f
    vpextrd edx, xmm0, \env
    mov edx, [r11 + rdx*8 + {envs} + {o_ls}]
    test edx, edx
    jz 7f
    shl rdx, 32
    or \list, rdx
    mov rdx, [rip + {mult}]
    imul rdx, \list
    shr rdx, 64 - {list_bits}
    shl edx, 4
    add rdx, [rip + LKE_W_LISTS]
    cmp [rdx], \list
    jne \slow
    mov \list32, [rdx + 8]
7:
.endm
# the same words as `trace`; only in the builds `flow_trace` and `audit`
.macro LKE_W_TRACE
    mov rax, [rip + LKE_W_TRACED]
    vmovq rsi, xmm0
    crc32 rax, rsi
    vpextrq rsi, xmm0, 1
    crc32 rax, rsi
    vmovq rsi, xmm1
    crc32 rax, rsi
    vpextrq rsi, xmm1, 1
    sub rsi, [rip + LKE_W_BASE]
    crc32 rax, rsi
    mov [rip + LKE_W_TRACED], rax
.endm
# Two closures meet, looked up: ecx and edx their nodes, xmm0 the two words, xmm1 the counters, binders and round.
# On to \next when they are equal once what is on the stack is. root: the first pair of a comparison, not remembered;
# binder: where two binders of the same kind go, with xmm0 and xmm1; begun: the pair is counted already

# cl_open of engine_walk.rs in machine code, for a closure n = eax, e = esi, k = 0, deep 3, own false: al = 1 open, 0 not.
# Preserves ecx and edx (the two nodes of the pair), reloads rdi (infos); clobbers rax, rsi, r12, r13, rcx, rdx.
# The frames of the recursion lie at [rsp + 208 + 8 d] (mask) and [rsp + 240 + 8 d] (env, deep), d = rdi.
.macro LKE_W_CLOPEN ret
    vmovd xmm6, ecx
    vmovd xmm7, edx
    mov r12d, eax
    mov r13d, esi
    mov ecx, 3
    xor edi, edi
.Lcl_frame\@:
    movzx eax, word ptr [r8 + r12*8 + {o_cell}]
    test eax, eax
    jnz .Lcl_true\@
    movzx eax, word ptr [r8 + r12*8 + {o_range}]
    cmp eax, {mask_bits}
    ja .Lcl_false\@
    test ecx, ecx
    jz .Lcl_false\@
    mov rsi, [r8 + r12*8]
    test rsi, rsi
    jz .Lcl_false\@
.Lcl_bit\@:
    tzcnt rax, rsi
    blsr rsi, rsi
    mov edx, [r11 + r13*8 + {envs} + {o_off}]
    add edx, [r11 + r13*8 + {envs} + {o_len}]
    sub edx, eax
    dec edx
    mov eax, [r11 + rdx*8]
    mov edx, [r11 + rdx*8 + 4]
    test eax, eax
    jnz .Lcl_recurse\@
    mov rax, [rsp + 56]
    mov eax, [rax + {chain_len}]
    cmp edx, eax
    jae .Lcl_next\@
    mov eax, [r11 + rdx*4 + {chain}]
    shl eax, 4
    cmp dword ptr [r11 + rax + {cells} + {o_val}], 0
    je .Lcl_true\@
    jmp .Lcl_next\@
.Lcl_recurse\@:
    mov [rsp + rdi*8 + 208], rsi
    mov [rsp + rdi*8 + 240], r13d
    mov [rsp + rdi*8 + 244], ecx
    inc edi
    mov r12d, eax
    mov r13d, edx
    dec ecx
    jmp .Lcl_frame\@
.Lcl_next\@:
    test rsi, rsi
    jnz .Lcl_bit\@
.Lcl_false\@:
    test edi, edi
    jz .Lcl_ret0\@
    dec edi
    mov rsi, [rsp + rdi*8 + 208]
    mov r13d, [rsp + rdi*8 + 240]
    mov ecx, [rsp + rdi*8 + 244]
    jmp .Lcl_next\@
.Lcl_true\@:
    mov eax, 1
    jmp .Lcl_ret\@
.Lcl_ret0\@:
    xor eax, eax
.Lcl_ret\@:
    vmovd ecx, xmm6
    vmovd edx, xmm7
    movabs rdi, {infos}
    jmp \ret
.endm
# One side of a pair at .Lslow: a spine whose head is a variable of its environment (counter 0) is reduced here as
# core_at and beta_clo do (walk_eq.rs): the environment is made as new_env does, the slots of the lambda's
# environment copied four at a time, the arguments looked up in the side's environment. The side becomes
# (body, new environment), counter 0; a body that is a variable is looked up, and a spine again is reduced again.
# What core_at would do more of (a LET, a spine of a lambda or of a let, a head that is an application or a let)
# goes to the plain version with the old closure and stop/etop put back. A step made is held to `below`: the
# pair in work has a node and the old closure is not open (cl_open), then the answer is not known.
# \node32/\node64: the side's node; \envd: its environment in xmm0; \countd: its counter in xmm1;
# \qimm: the qword of xmm0; \oldn/\olde/\chg: scratch in the frame; done/plain/no: labels.
.macro LKE_W_BETA_SIDE node32, node64, envd, countd, qimm, oldn, olde, chg, done, plain, no
    movzx eax, byte ptr [r8 + \node64*8 + {o_tag}]
    cmp al, {app}
    jne .Lbs_notapp\@
    mov r12d, [r8 + \node64*8 + {o_head}]
    movzx eax, byte ptr [r8 + r12*8 + {o_tag}]
    cmp al, {bvar}
    jne .Lbs_headother\@
    vpextrd eax, xmm1, \countd
    test eax, eax
    jnz \plain
    mov [rsp + \oldn], \node32
    vpextrd eax, xmm0, \envd
    mov [rsp + \olde], eax
    mov dword ptr [rsp + \chg], 0
    mov rsi, [rsp + 56]
    mov eax, [rsi + {o_stop}]
    mov [rsp + 160], eax
    mov eax, [rsi + {o_etop}]
    mov [rsp + 164], eax
    jmp .Lbs_step\@
.Lbs_notapp\@:
    cmp al, {let_}
    je \plain
    jmp \done
.Lbs_headother\@:
    cmp al, {const_}
    je \done
    jmp \plain
.Lbs_step\@:
    mov [rsp + 200], \node32
    vpextrd r13d, xmm0, \envd
    mov r12d, [r8 + \node64*8 + {o_head}]
.Lbs_look\@:
    mov eax, [r8 + r12*8 + {o_a}]
    mov esi, [r11 + r13*8 + {envs} + {o_off}]
    add esi, [r11 + r13*8 + {envs} + {o_len}]
    sub esi, eax
    dec esi
    mov eax, [r11 + rsi*8]
    mov r13d, [r11 + rsi*8 + 4]
    mov r12d, eax
    cmp byte ptr [r8 + r12*8 + {o_tag}], {bvar}
    je .Lbs_look\@
    test r12d, r12d
    jz .Lbs_fail\@
    movzx eax, byte ptr [r8 + r12*8 + {o_tag}]
    cmp al, {lam}
    jne .Lbs_fail\@
    movzx eax, byte ptr [r8 + \node64*8 + {o_nargs}]
    cmp eax, {nargs_64}
    jb .Lbs_haven\@
    mov esi, [rsp + 200]
    xor eax, eax
.Lbs_count\@:
    inc eax
    mov esi, [r8 + rsi*8 + {o_a}]
    cmp byte ptr [r8 + rsi*8 + {o_tag}], {app}
    je .Lbs_count\@
.Lbs_haven\@:
    mov [rsp + 192], eax
    cmp eax, 1
    jne .Lbs_chain0\@
    mov esi, [r8 + r12*8 + {o_b}]
    jmp .Lbs_bodyok\@
.Lbs_chain0\@:
    mov rsi, r12
    mov r12d, eax
.Lbs_chain\@:
    cmp byte ptr [r8 + rsi*8 + {o_tag}], {lam}
    jne .Lbs_fail\@
    mov esi, [r8 + rsi*8 + {o_b}]
    dec r12d
    jnz .Lbs_chain\@
.Lbs_bodyok\@:
    mov [rsp + 168], esi
    mov eax, [r11 + r13*8 + {envs} + {o_ls}]
    mov \node32, eax
    mov eax, [r11 + r13*8 + {envs} + {o_off}]
    mov r12d, [r11 + r13*8 + {envs} + {o_len}]
    mov [rsp + 180], r12d
    mov r13d, eax
    mov eax, [rsp + 192]
    add r12d, eax
    mov rsi, [rsp + 56]
    mov eax, [rsi + {o_stop}]
    mov [rsp + 176], eax
    add eax, r12d
    mov [rsp + 196], eax
    add eax, {depth}
    cmp eax, {slots_max}
    ja .Lbs_fail\@
    mov eax, [rsi + {o_etop}]
    mov [rsp + 184], eax
    cmp eax, {envs_max_eu}
    jae .Lbs_fail\@
    mov [rsp + 172], eax
    mov [r11 + rax*8 + {envs} + {o_len}], r12d
    mov [r11 + rax*8 + {envs} + {o_ls}], \node32
    mov \node32, [rsp + 176]
    mov [r11 + rax*8 + {envs} + {o_off}], \node32
    mov dword ptr [r11 + rax*8 + {envs} + 12], 0
    mov eax, [rsp + 196]
    mov [rsi + {o_stop}], eax
    mov eax, [rsp + 184]
    add eax, 2
    mov [rsi + {o_etop}], eax
    lea rax, [r11 + r13*8]
    lea rsi, [r11 + \node64*8]
    mov r12d, [rsp + 180]
    add r12d, 3
    shr r12d, 2
    jz .Lbs_copied\@
.Lbs_copy4\@:
    vmovdqu ymm2, [rax]
    vmovdqu [rsi], ymm2
    add rax, 32
    add rsi, 32
    dec r12d
    jnz .Lbs_copy4\@
.Lbs_copied\@:
    mov r12d, [rsp + 192]
    dec r12d
    mov r13d, [rsp + 200]
.Lbs_arg\@:
    mov eax, [r8 + r13*8 + {o_b}]
    vpextrd esi, xmm0, \envd
.Lbs_arglook\@:
    cmp byte ptr [r8 + rax*8 + {o_tag}], {bvar}
    jne .Lbs_argstore\@
    mov \node32, [r8 + rax*8 + {o_a}]
    mov eax, [r11 + rsi*8 + {envs} + {o_off}]
    add eax, [r11 + rsi*8 + {envs} + {o_len}]
    sub eax, \node32
    dec eax
    mov \node32, [r11 + rax*8]
    mov esi, [r11 + rax*8 + 4]
    mov eax, \node32
    jmp .Lbs_arglook\@
.Lbs_argstore\@:
    mov \node32, [rsp + 176]
    add \node32, [rsp + 180]
    add \node32, r12d
    mov [r11 + \node64*8], eax
    mov [r11 + \node64*8 + 4], esi
    mov r13d, [r8 + r13*8 + {o_a}]
    dec r12d
    jns .Lbs_arg\@
    mov eax, [rsp + 168]
    mov esi, [rsp + 172]
.Lbs_bodylook\@:
    cmp byte ptr [r8 + rax*8 + {o_tag}], {bvar}
    jne .Lbs_bodydone\@
    mov \node32, [r8 + rax*8 + {o_a}]
    mov eax, [r11 + rsi*8 + {envs} + {o_off}]
    add eax, [r11 + rsi*8 + {envs} + {o_len}]
    sub eax, \node32
    dec eax
    mov \node32, [r11 + rax*8]
    mov esi, [r11 + rax*8 + 4]
    mov eax, \node32
    jmp .Lbs_bodylook\@
.Lbs_bodydone\@:
    mov \node32, eax
    shl rsi, 32
    or rax, rsi
    # its counter was asked at the start: 0, as `core_at` gives it back
    vpinsrq xmm0, xmm0, rax, \qimm
    mov dword ptr [rsp + \chg], 1
    movzx eax, byte ptr [r8 + \node64*8 + {o_tag}]
    cmp al, {app}
    jne .Lbs_new_notapp\@
    mov r12d, [r8 + \node64*8 + {o_head}]
    movzx eax, byte ptr [r8 + r12*8 + {o_tag}]
    cmp al, {bvar}
    je .Lbs_step\@
    cmp al, {const_}
    je .Lbs_ok\@
    jmp .Lbs_rollback\@
.Lbs_new_notapp\@:
    cmp al, {let_}
    je .Lbs_rollback\@
.Lbs_ok\@:
    vmovd eax, xmm3
    test eax, eax
    jz \done
    mov eax, [rsp + \oldn]
    mov esi, [rsp + \olde]
    LKE_W_CLOPEN .Lbs_clret\@
.Lbs_clret\@:
    test al, al
    jnz \done
    jmp \no
.Lbs_fail\@:
    cmp dword ptr [rsp + \chg], 0
    je \plain
.Lbs_rollback\@:
    mov rsi, [rsp + 56]
    mov eax, [rsp + 160]
    mov [rsi + {o_stop}], eax
    mov eax, [rsp + 164]
    mov [rsi + {o_etop}], eax
    mov eax, [rsp + \oldn]
    mov esi, [rsp + \olde]
    mov \node32, eax
    shl rsi, 32
    or rax, rsi
    vpinsrq xmm0, xmm0, rax, \qimm
    jmp \plain
.endm
.macro LKE_W_PAIR gen root next binder begun=0 more=0
.if \begun == 0
    inc dword ptr [rip + {walk} + {pairs}]
.if {trace}
    LKE_W_TRACE
.endif
.endif
.Lcmp\@:
    mov eax, [r8 + rcx*8 + {o_tag}]
    mov esi, [r8 + rdx*8 + {o_tag}]
    cmp al, {app}
    jne .Lother\@
    xor esi, eax
    test esi, 0xff00ff
    jnz .Ldiffer\@
    test eax, {many}
    jnz .Lslow_many\@
    mov r12d, [r8 + rcx*8 + {o_head}]
    mov r13d, [r8 + rdx*8 + {o_head}]
    mov esi, [r8 + r12*8 + {o_tag}]
    cmp sil, {const_}
    jne .Lslow_hx\@
    cmp r12d, r13d
    jne .Lheads\@
    test esi, {f_lp} << 8
    jnz .Llevels\@
.Lwait\@:
    cmp ecx, edx
    je .Lnode\@
    LKE_W_SHAPED .Lput\@
    je \next
    mov r12d, [r8 + rcx*8 + {o_head}]
.Lput\@:
    mov esi, [r8 + r12*8 + {o_a}]
    shl rsi, 6
    test byte ptr [rdi + rsi + {o_seen}], {s_tele}
    jz .Lslow\@
    mov rsi, [rdi + rsi + {o_pmask}]
.if \root
    # the first pair of a comparison: straight into its arguments as `.Lw_take` would leave them; the item is not
    # written (r14 = first() = end). The room test of condition 6 is needless: the item would stand at items[0] and
    # ROOM >= 1. The work test of condition 58 decides only which pairs are remembered, and the first pair is not.
    jmp .Lw_first_args
.else
    cmp r14, offset {flow} + {items} + 48 * {room}
    jae .Lw_no
    mov [r14 + 32], rsi
    movzx esi, byte ptr [r8 + rcx*8 + {o_nargs}]
    mov [r14 + 40], rsi
    vinserti128 ymm2, ymm0, xmm1, 1
    vmovdqu [r14], ymm2
    cmp eax, {work} << 24
    jb .Lpush\@
    cmp dword ptr [r8 + rdx*8 + {o_tag}], {work} << 24
    jb .Lpush\@
    cmp dword ptr [rip + {walk} + {pairs}], {remember}
    jbe .Lpush\@
    xor esi, esi
    crc32 rsi, qword ptr [r14]
    crc32 rsi, qword ptr [r14 + 8]
    and esi, {memo_last}
    shl esi, 5
    vpxor ymm4, ymm2, [rsi + {walk} + {memo}]
    vptest ymm4, ymm4
    jz \next
    vmovdqu [rsi + {walk} + {memo}], ymm2
    cmp eax, {kw} << 24
    jae .Lkept\@
    cmp dword ptr [r8 + rdx*8 + {o_tag}], {kw} << 24
    jae .Lkept\@
.Lpush\@:
.if \gen == 1
    add r14, 48
    jmp \next
.else
    # Only from ARGS, no REST. The item was already written in full.
    dec r15d
    jz .Lw_popped
    add r14, 48
    jmp \more
.endif
.endif
.Llevels\@:
    # one node as both heads: the levels of the two environments, else the lists
    vpextrd esi, xmm0, 1
    vpextrd r13d, xmm0, 3
    mov esi, [r11 + rsi*8 + {envs} + {o_ls}]
    cmp esi, [r11 + r13*8 + {envs} + {o_ls}]
    je .Lwait\@
    mov r13d, r12d
    jmp .Llists\@
.Lheads\@:
    cmp byte ptr [r8 + r13*8 + {o_tag}], {const_}
    jne .Lslow_hy\@
    mov esi, [r8 + r12*8 + {o_a}]
    cmp esi, [r8 + r13*8 + {o_a}]
    jne .Lw_no
.Llists\@:
    # key (level list of head x, ls of x, level list of head y, ls of y): a hit says the two resolved lists are the
    # same number; the whole key is compared; key 0 is empty and says equal (both lists are the empty list)
    vmovd xmm2, dword ptr [r8 + r12*8 + {o_b}]
    vpinsrd xmm2, xmm2, dword ptr [r8 + r13*8 + {o_b}], 2
    vmovdqa xmm4, [rip + {mask}]
    vpgatherdd xmm2, [r11 + xmm0*8 + {envs} + {o_ls}], xmm4
    vmovq rdx, xmm2
    imul rdx, [rip + {mult}]
    shr rdx, 64 - {head_bits}
    shl edx, 4
    vpxor xmm4, xmm2, [rdx + {heads}]
    vptest xmm4, xmm4
    jz .Llists_yes\@
    # a miss: today's way, the two lists by the memo of sub_list; the slot offset waits in xmm4 for the write
    vmovq xmm4, rdx
    mov esi, [r8 + r12*8 + {o_b}]
    mov eax, [r8 + r13*8 + {o_b}]
    LKE_W_LIST rsi, esi, r12, 1, .Lslow\@
    LKE_W_LIST rax, eax, r13, 3, .Lslow\@
    # lists with other numbers may be equal
    cmp esi, eax
    jne .Lslow\@
    # remember the answer, only for nodes of the file (below 2^31; the engine's are given out again)
    or r13d, r12d
    js .Llists_yes\@
    vmovq rdx, xmm4
    vmovdqu [rdx + {heads}], xmm2
.Llists_yes\@:
    vpextrd edx, xmm0, 2
    mov eax, [r8 + rcx*8 + {o_tag}]
    # two heads or two substitutions of levels: that is no yes for `f_shape`
    cmp ecx, edx
    je .Lnode\@
    jmp .Lput\@
.Lnode\@:
    # one node: in the same environment under as many binders it is the same term
    vpextrd esi, xmm0, 1
    vpextrd r13d, xmm0, 3
.if \gen
    vmovq r12, xmm1
    cmp esi, r13d
    jne 2f
    rorx rsi, r12, 32
    cmp rsi, r12
    je \next
    jmp .Lslow\@
2:  test r12, r12
    jnz .Lslow\@
.else
    cmp esi, r13d
    je \next
.endif
    # In two environments and under no binder of the comparison: equal if every variable it reads and its levels are
    # (`f_node`). Else the plain version
    test eax, {f_wide} << 8
    jnz .Lslow\@
    test eax, {f_lp} << 8
    jz 2f
    mov r12d, [r11 + rsi*8 + {envs} + {o_ls}]
    cmp r12d, [r11 + r13*8 + {envs} + {o_ls}]
    jne .Lslow\@
2:  mov r12d, [r11 + rsi*8 + {envs} + {o_off}]
    add r12d, [r11 + rsi*8 + {envs} + {o_len}]
    mov esi, [r11 + r13*8 + {envs} + {o_off}]
    add esi, [r11 + r13*8 + {envs} + {o_len}]
    lea r12, [r11 + r12*8 - 8]
    lea r13, [r11 + rsi*8 - 8]
    mov rax, [r8 + rcx*8]
    test rax, rax
    jz \next
    .p2align 4
2:  tzcnt rsi, rax
    neg rsi
    mov rdx, [r12 + rsi*8]
    cmp rdx, [r13 + rsi*8]
    jne .Lslow\@
    blsr rax, rax
    jnz 2b
    jmp \next
.Lother\@:
    # x is no application
    cmp al, sil
    jne .Lforms\@
    cmp ecx, edx
    je .Lalone\@
    cmp al, {const_}
    je .Lconst\@
    cmp al, {lam}
    je \binder
    cmp al, {pi}
    je \binder
    jmp .Ldeep\@
.Lalone\@:
    test ecx, ecx
    jz .Lvars\@
    # one node, no application: closed and without levels. A `let` is opened first, as the plain version does
    test dword ptr [r8 + rcx*8 + {o_range}], {open}
    jnz .Lalone_open\@
    cmp al, {let_}
    jne \next
    jmp .Ldeep\@
.Lalone_open\@:
    # one node in two environments: a sort or a constant is equal when the two ls are the same
    cmp al, {sort}
    je .Lalone_ls\@
    cmp al, {const_}
    jne .Ldeep\@
.Lalone_ls\@:
    vpextrd esi, xmm0, 1
    vpextrd r13d, xmm0, 3
    mov esi, [r11 + rsi*8 + {envs} + {o_ls}]
    cmp esi, [r11 + r13*8 + {envs} + {o_ls}]
    je \next
    jmp .Ldeep\@
.Lvars\@:
    # two variables of the context
    vmovq rax, xmm0
    vpextrq rsi, xmm0, 1
    cmp rax, rsi
    je \next
    jmp .Lw_no
.Lconst\@:
    # two constants, the same with the same levels
    mov r12d, [r8 + rcx*8 + {o_a}]
    cmp r12d, [r8 + rdx*8 + {o_a}]
    jne .Lw_no
    mov r12d, ecx
    mov r13d, edx
    # key (level list of x, ls of x, level list of y, ls of y): a hit says the two resolved lists are the same number
    vmovd xmm2, dword ptr [r8 + r12*8 + {o_b}]
    vpinsrd xmm2, xmm2, dword ptr [r8 + r13*8 + {o_b}], 2
    vmovdqa xmm4, [rip + {mask}]
    vpgatherdd xmm2, [r11 + xmm0*8 + {envs} + {o_ls}], xmm4
    vmovq rdx, xmm2
    imul rdx, [rip + {mult}]
    shr rdx, 64 - {head_bits}
    shl edx, 4
    vpxor xmm4, xmm2, [rdx + {heads}]
    vptest xmm4, xmm4
    jz \next
    vmovq xmm4, rdx
    mov esi, [r8 + r12*8 + {o_b}]
    mov eax, [r8 + r13*8 + {o_b}]
    LKE_W_LIST rsi, esi, r12, 1, .Lslow\@
    LKE_W_LIST rax, eax, r13, 3, .Lslow\@
    cmp esi, eax
    jne .Ldeep\@
    or r13d, r12d
    js \next
    vmovq rdx, xmm4
    vmovdqu [rdx + {heads}], xmm2
    jmp \next
.Lcell\@:
    # position eax of the context (x or y) against the node edx, the engine's own for a variable: is it this variable's?
    mov rsi, [rsp + 56]
    cmp rax, [rsi + {chain_len}]
    jae .Lw_no
    mov eax, [r11 + rax*4 + {chain}]
    shl rax, 4
    cmp edx, [r11 + rax + {cells} + {o_node}]
    je \next
    jmp .Lw_no
.Ldiffer\@:
    # x is an application, y none, or one with another number of arguments
    mov esi, [r8 + rdx*8 + {o_tag}]
.Lforms\@:
    test ecx, ecx
    jnz 2f
    vpextrd eax, xmm0, 1
    cmp sil, {cell}
    je .Lcell\@
    xor eax, eax
2:  test edx, edx
    jnz 2f
    cmp al, {cell}
    jne 2f
    mov edx, ecx
    vpextrd eax, xmm0, 3
    jmp .Lcell\@
2:  # Two different forms. A side stays what it is unless it is a `let`, a variable's own node, or an application whose
    # head is no constant; when both stay they are not known to be equal
    cmp al, {app}
    jne 2f
    mov r12d, [r8 + rcx*8 + {o_head}]
    cmp byte ptr [r8 + r12*8 + {o_tag}], {const_}
    jne .Lslow_hx2\@
2:  cmp sil, {app}
    jne 2f
    mov r13d, [r8 + rdx*8 + {o_head}]
    cmp byte ptr [r8 + r13*8 + {o_tag}], {const_}
    jne .Lslow_hy2\@
2:  mov r12d, 1 << {let_}
    bt r12d, eax
    jc .Ldeep\@
    bt r12d, esi
    jc .Ldeep\@
    jmp .Lw_no
.if \root == 0
.Lkept\@:
    # was it found equal before in this run, in any context (`f_kept`)? Both nodes are the file's, and exact masks
    or eax, [r8 + rdx*8 + {o_tag}]
    test eax, {f_wide} << 8
    jnz .Lpush\@
    mov esi, ecx
    or esi, edx
    js .Lpush\@
    mov r12, [r8 + rcx*8]
    LKE_W_STEP \gen, 1, 20, .Lpush\@, 0
    mov ecx, [r14 + 8]
    mov r12, [r8 + rcx*8]
    LKE_W_STEP \gen, 3, 16, .Lpush\@, 1
    # the key: both nodes, and the levels put in where a node has some
    mov ecx, [r14]
    mov edx, [r14 + 8]
    xor eax, eax
    xor r12d, r12d
    test byte ptr [r8 + rcx*8 + {o_flags}], {f_lp}
    jz 2f
    vpextrd eax, xmm0, 1
    mov eax, [r11 + rax*8 + {envs} + {o_ls}]
2:  test byte ptr [r8 + rdx*8 + {o_flags}], {f_lp}
    jz 2f
    vpextrd r12d, xmm0, 3
    mov r12d, [r11 + r12*8 + {envs} + {o_ls}]
    shl r12, 32
2:  or rax, r12
    shl rdx, 32
    or rcx, rdx
    rorx rsi, rax, 64 - 23
    xor rsi, rcx
    imul rsi, [rip + {mult}]
    shr rsi, 64 - {seen_bits}
    shl esi, 4
    cmp [rsi + {walk} + {seen}], rcx
    jne 2f
    cmp [rsi + {walk} + {seen} + 8], rax
    je \next
    # it waits until the comparison says yes; when there is no place it is compared as any other
2:  mov rsi, [rip + {walk} + {nf}]
    cmp rsi, {wait}
    jae .Lpush\@
    inc qword ptr [rip + {walk} + {nf}]
    shl esi, 4
    mov [rsi + {walk} + {found}], rcx
    mov [rsi + {walk} + {found} + 8], rax
    jmp .Lpush\@
.endif
.Lslow_beta\@:
    LKE_W_BETA_SIDE ecx, rcx, 1, 1, 0, 136, 140, 152, .Lslow_by\@, .Lslow_plain\@, .Lw_no
.Lslow_by\@:
    LKE_W_BETA_SIDE edx, rdx, 3, 0, 1, 144, 148, 156, .Lslow_cmp\@, .Lslow_plain\@, .Lw_no
.Lslow_cmp\@:
    jmp .Lcmp\@
.Lslow_hx\@:
    cmp sil, {bvar}
    je .Lslow_beta\@
    jmp .Ldeep\@
.Lslow_hy\@:
    movzx eax, byte ptr [r8 + r13*8 + {o_tag}]
    cmp al, {bvar}
    je .Lslow_beta\@
    jmp .Ldeep\@
.Lslow_hx2\@:
    cmp byte ptr [r8 + r12*8 + {o_tag}], {bvar}
    je .Lslow_beta\@
    jmp .Ldeep\@
.Lslow_hy2\@:
    cmp byte ptr [r8 + r13*8 + {o_tag}], {bvar}
    je .Lslow_beta\@
    jmp .Ldeep\@
.Lslow_many\@:
    mov r12d, [r8 + rcx*8 + {o_head}]
    cmp byte ptr [r8 + r12*8 + {o_tag}], {bvar}
    je .Lslow_beta\@
    mov r13d, [r8 + rdx*8 + {o_head}]
    cmp byte ptr [r8 + r13*8 + {o_tag}], {bvar}
    je .Lslow_beta\@
    jmp .Ldeep\@
.Lslow\@:
.Lslow_plain\@:
    LKE_W_LEAVE
    vmovq rsi, xmm0
    vpextrq rdx, xmm0, 1
    vmovq rcx, xmm1
    vpextrq r8, xmm1, 1
    mov r9, r14
    call {w_pair}
.if \root
    test rax, rax
    jz .Lw_no
    mov r14, rax
    LKE_W_SAME
.else
    LKE_W_BACK \gen
.endif
    jmp \next
.Ldeep\@:
    # `pair` would only go on to `f_slow`: straight there, the new top in FLOW.sp. The pair in work is ymm3, as in
    # LKE_W_LEAVE: the frame holds it only for the loops with binders
    vmovdqu [rip + {flow} + {cur}], ymm3
    mov [rsp + 64], r9
    mov [rsp + 72], r10
    vzeroupper
    vmovq rdi, xmm0
    vpextrq rsi, xmm0, 1
    vmovq rdx, xmm1
    vpextrq rcx, xmm1, 1
    mov r8, r14
    mov r9, [rsp + 56]
    mov [rip + {flow} + {sp}], r14
    call {w_slow}
    test al, al
    jz .Lw_no
.if \root
    mov r14, [rip + {flow} + {sp}]
    LKE_W_SAME
.else
    mov rax, [rip + {flow} + {sp}]
    LKE_W_BACK \gen
.endif
    jmp \next
.endm
# Do all variables of the mask r12, read in the environment that lies in dword \env of xmm0 under the binders counted at
# \count of the item at r14, stand for variables of the context that lie as far apart as they do (`f_shift`)? rdx: the
# position of the first one, 0 without variables; second: it must be what rdx was. No: \no
.macro LKE_W_STEP gen env count no second
    xor eax, eax
    test r12, r12
    jz 6f
    vpextrd esi, xmm0, \env
    mov r13d, [r11 + rsi*8 + {envs} + {o_off}]
    add r13d, [r11 + rsi*8 + {envs} + {o_len}]
.if \gen
    add r13d, [r14 + \count]
.endif
    lea r13, [r11 + r13*8 - 8]
    tzcnt rsi, r12
.if \gen
    cmp esi, [r14 + \count]
    jae 3f
    mov eax, [r14 + 28]
    sub eax, esi
    dec eax
    shl rax, 32
    neg rsi
    jmp 4f
3:
.endif
    neg rsi
    mov rax, [r13 + rsi*8]
    test eax, eax
    jnz \no
    # rcx: position + number of the variable, the same for all
4:  shl rsi, 32
    mov rcx, rax
    sub rcx, rsi
6:
.if \second
    cmp rax, rdx
    jne \no
.else
    mov rdx, rax
.endif
    jmp 5f
    .p2align 4
2:  tzcnt rsi, r12
.if \gen
    cmp esi, [r14 + \count]
    jae 3f
    mov eax, [r14 + 28]
    dec eax
    shl rax, 32
    cmp rax, rcx
    jne \no
    jmp 5f
3:
.endif
    neg rsi
    mov rax, [r13 + rsi*8]
    shl rsi, 32
    sub rax, rsi
    cmp rax, rcx
    jne \no
5:  blsr r12, r12
    jnz 2b
.endm
# variable \r of a side: its slot. \zero the slot of variable 0, \count where the side's own binders are counted
.macro LKE_W_VAR gen r r32 zero count
.if \gen
    mov \r32, [r8 + \r*8 + {o_a}]
    cmp \r32, [rsp + \count]
    jae 6f
    # a binder of the comparison: position (binders open in all) - 1 - i
    not \r32
    add \r32, [rsp + 28]
    shl \r, 32
    jmp 5f
6:
    neg \r
    mov \r, [\zero + \r*8]
5:
.else
    # In gen 0 the base is the one-past slot index. An in-scope
    # variable i has 0 < off+len-i <= SLOTS_MAX. rsi is scratch.
    mov esi, \zero\()d
    sub esi, [r8 + \r*8 + {o_a}]
    mov \r, [r11 + rsi*8 - 8]
.endif
.endm
# variable \r of a side of the pair of binders: its slot. \env the environment, \count the side's counter
.macro LKE_W_LOOK r r32 env count
    mov \r32, [r8 + \r*8 + {o_a}]
    cmp \r32, [rsp + \count]
    jae 6f
    not \r32
    add \r32, [rsp + 124]
    shl \r, 32
    jmp 5f
6:  mov eax, [rsp + \env]
    mov esi, [r11 + rax*8 + {envs} + {o_off}]
    add esi, [r11 + rax*8 + {envs} + {o_len}]
    add esi, [rsp + \count]
    sub esi, \r32
    mov \r, [r11 + rsi*8 - 8]
5:
.endm
# the pair of xmm0 and xmm1 to the function \f of the plain version
.macro LKE_W_ODD next f
    LKE_W_LEAVE
    vmovq rsi, xmm0
    vpextrq rdx, xmm0, 1
    vmovq rcx, xmm1
    vpextrq r8, xmm1, 1
    mov r9, r14
    call \f
    LKE_W_BACK 1
    jmp \next
.endm
# Two nodes, ecx and edx, of the file and with as much work, eax what is known of the first: do they have one shape, and
# are their variables the same? The answer is in the zero flag, set for yes; \no when they are not asked. A no says
# nothing about the pair. rcx, rdx, eax, xmm0 and xmm1 are as before then
.macro LKE_W_SHAPED no
.if {least}
    cmp eax, {least} << 24
    jb \no
.endif
    mov esi, [r8 + rdx*8 + {o_tag}]
    xor esi, eax
    cmp esi, 1 << 24
    jae \no
    mov esi, ecx
    or esi, edx
    js \no
    call .Lw_shape
.endm
# the arguments of the pair in work, the last one first
.macro LKE_W_ARGS gen masked=0
.Larg\@:
.if (\gen == 1) || \masked
    shl qword ptr [rsp + 32], 1
    jc .Lnext\@
.endif
    mov ecx, [r8 + rbx*8 + {o_b}]
    mov edx, [r8 + rbp*8 + {o_b}]
    cmp byte ptr [r8 + rcx*8 + {o_tag}], {bvar}
    je .Lx\@
.Lxstays\@:
    cmp byte ptr [r8 + rdx*8 + {o_tag}], {bvar}
    je .Ly\@
    # no variable
    cmp ecx, edx
    je .Lsame\@
.Ltwo\@:
    vpinsrd xmm0, xmm3, ecx, 0
    vpinsrd xmm0, xmm0, edx, 2
.if \gen
    vmovdqa xmm1, xmm5
.endif
.Lpair\@:
    LKE_W_PAIR \gen, 0, .Lnext\@, .Lbinder\@, 0, .Lmore\@
.Lbinder\@:
.if \gen
    lea rax, [rip + .Lnext\@]
    mov [rsp + 80], rax
    jmp .Lw_binder
.else
    lea rax, [rip + 2f]
    mov [rsp + 80], rax
    jmp .Lw_binder
    # xmm1 is the same for all arguments, but for the round; the pair in work is ymm3
2:  vextracti128 xmm1, ymm3, 1
    vpinsrd xmm1, xmm1, dword ptr [rip + {walk} + {round}], 2
    jmp .Lnext\@
.endif
.Lsame\@:
    # one node: closed and without levels, or in one environment under as many binders
    test dword ptr [r8 + rcx*8 + {o_range}], {open}
    jz .Lnext\@
    # without binders the environments are in xmm3, the pair in work (with binders: [rsp], stored for the loop)
    vpextrd eax, xmm3, 1
    vpextrd esi, xmm3, 3
    cmp eax, esi
    jne .Ltwo\@
.if \gen
    mov eax, [rsp + 16]
    cmp eax, [rsp + 20]
    jne .Ltwo\@
.endif
    .p2align 4
.Lnext\@:
    dec r15d
.if \gen == 1
    jz .Lend\@
.else
    jz .Lw_take
.endif
.Lmore\@:
    mov ebx, [r8 + rbx*8 + {o_a}]
    mov ebp, [r8 + rbp*8 + {o_a}]
.if \gen || \masked
    jmp .Larg\@
.else
    mov ecx, [r8 + rbx*8 + {o_b}]
    mov edx, [r8 + rbp*8 + {o_b}]
    cmp byte ptr [r8 + rcx*8 + {o_tag}], {bvar}
    jne .Lxstays\@
.endif
.Lx\@:
    cmp byte ptr [r8 + rdx*8 + {o_tag}], {bvar}
    jne .Lxonly\@
    # two variables
    LKE_W_VAR \gen, rcx, ecx, r9, 20
    LKE_W_VAR \gen, rdx, edx, r10, 16
    cmp rcx, rdx
    je .Lnext\@
    mov eax, ecx
    mov esi, edx
    cmp byte ptr [r8 + rax*8 + {o_tag}], {bvar}
    je .Lagain\@
    cmp byte ptr [r8 + rsi*8 + {o_tag}], {bvar}
    je .Lagain\@
    cmp eax, esi
    jne .Lxpair2\@
    test eax, eax
    jz .Lxpair2\@
    test dword ptr [r8 + rax*8 + {o_range}], {open}
    jz .Lnext\@
.Lxpair2\@:
    vmovq xmm0, rcx
    vpinsrq xmm0, xmm0, rdx, 1
.if \gen
    vpxor xmm1, xmm1, xmm1
    vpblendd xmm1, xmm5, xmm1, 3
.endif
    mov ecx, ecx
    mov edx, edx
    jmp .Lpair\@
    # a variable on the side of x only
.Lxonly\@:
    LKE_W_VAR \gen, rcx, ecx, r9, 20
    cmp ecx, edx
    je .Lmaybe_x\@
    mov eax, ecx
    # node 0 has a tag of its own (NIL): above BVAR is no variable and no node 0, equal is a variable again
    cmp byte ptr [r8 + rax*8 + {o_tag}], {bvar}
    ja .Lxpair\@
    je .Lagain\@
    # node 0: a variable of the context (position in the high half of rcx); the other side's node a CELL?
    cmp byte ptr [r8 + rdx*8 + {o_tag}], {cell}
    jne .Lxpair\@
    inc dword ptr [rip + {walk} + {pairs}]
.if {trace}
    vpinsrq xmm0, xmm3, rcx, 0
    vpinsrd xmm0, xmm0, edx, 2
.if \gen
    vpxor xmm1, xmm1, xmm1
    vpblendd xmm1, xmm5, xmm1, 2
.endif
    LKE_W_TRACE
.endif
    shr rcx, 32
    mov rsi, [rsp + 56]
    cmp rcx, [rsi + {chain_len}]
    jae .Lw_no
    mov eax, [r11 + rcx*4 + {chain}]
    shl rax, 4
    cmp edx, [r11 + rax + {cells} + {o_node}]
    je .Lnext\@
    jmp .Lw_no
.Lxpair\@:
    vpinsrq xmm0, xmm3, rcx, 0
    vpinsrd xmm0, xmm0, edx, 2
.if \gen
    vpxor xmm1, xmm1, xmm1
    vpblendd xmm1, xmm5, xmm1, 2
.endif
    mov ecx, ecx
    jmp .Lpair\@
.Lmaybe_x\@:
    # the node behind the variable is the other side's node (edx), no variable: closed, or in the same environment and no binder
    test dword ptr [r8 + rdx*8 + {o_range}], {open}
    jz .Lnext\@
    rorx rax, rcx, 32
    vpextrd esi, xmm3, 3
    cmp eax, esi
    jne .Lxpair\@
.if \gen
    cmp dword ptr [rsp + 16], 0
    jne .Lxpair\@
.endif
    jmp .Lnext\@
    # on the side of y only
.Ly\@:
    LKE_W_VAR \gen, rdx, edx, r10, 16
    cmp ecx, edx
    je .Lmaybe_y\@
    mov eax, edx
    cmp byte ptr [r8 + rax*8 + {o_tag}], {bvar}
    ja .Lypair\@
    je .Lagain\@
    # node 0: a variable of the context (position in the high half of rdx); the other side's node a CELL?
    cmp byte ptr [r8 + rcx*8 + {o_tag}], {cell}
    jne .Lypair\@
    inc dword ptr [rip + {walk} + {pairs}]
.if {trace}
    vpinsrd xmm2, xmm3, ecx, 0
    vpinsrq xmm0, xmm2, rdx, 1
.if \gen
    vpxor xmm1, xmm1, xmm1
    vpblendd xmm1, xmm5, xmm1, 1
.endif
    LKE_W_TRACE
.endif
    shr rdx, 32
    mov rsi, [rsp + 56]
    cmp rdx, [rsi + {chain_len}]
    jae .Lw_no
    mov eax, [r11 + rdx*4 + {chain}]
    shl rax, 4
    cmp ecx, [r11 + rax + {cells} + {o_node}]
    je .Lnext\@
    jmp .Lw_no
.Lypair\@:
    vpinsrd xmm2, xmm3, ecx, 0
    vpinsrq xmm0, xmm2, rdx, 1
.if \gen
    vpxor xmm1, xmm1, xmm1
    vpblendd xmm1, xmm5, xmm1, 1
.endif
    mov edx, edx
    jmp .Lpair\@
.Lmaybe_y\@:
    test dword ptr [r8 + rcx*8 + {o_range}], {open}
    jz .Lnext\@
    rorx rax, rdx, 32
    vpextrd esi, xmm3, 1
    cmp eax, esi
    jne .Lypair\@
.if \gen
    cmp dword ptr [rsp + 20], 0
    jne .Lypair\@
.endif
    jmp .Lnext\@
.Lagain\@:
    LKE_W_LEAVE
    lea rsi, [rip + {flow} + {cur}]
    mov edx, [r8 + rbx*8 + {o_b}]
    mov ecx, [r8 + rbp*8 + {o_b}]
    mov r8, r14
    call {w_again}
    LKE_W_BACK \gen
    jmp .Lnext\@
.Lend\@:
.if \gen == 1
    test byte ptr [rsp + 44], 1
    jz .Lw_take
    # a rest of the two spines
    LKE_W_LEAVE
    lea rsi, [rip + {flow} + {cur}]
    mov edx, [r8 + rbx*8 + {o_a}]
    mov ecx, [r8 + rbp*8 + {o_a}]
    mov r8, r14
    call {w_rest}
    LKE_W_BACK \gen
.endif
.if \gen != 2
    jmp .Lw_take
.endif
.endm
# `lke_w_first` is called from an `asm!` block that names r12-r15 clobbered (`w_first`), `lke_w_loop` saves them itself:
# here only rbx and rbp are saved
.macro LKE_W_ENTER
    push rbx
    push rbp
    sub rsp, 280
    mov [rsp + 56], rdi
.endm
    .globl lke_w_first
    .type lke_w_first, @function
    .p2align 6
lke_w_first:
    LKE_W_ENTER
    # no pair is in work
    vpxor xmm3, xmm3, xmm3
    vmovq xmm0, rsi
    vpinsrq xmm0, xmm0, rdx, 1
    vmovq xmm1, rcx
    vpinsrq xmm1, xmm1, r8, 1
    mov ecx, esi
    mov edx, edx
    mov r14d, offset {flow} + {items}
    mov [rsp + 48], r14
    LKE_W_SAME
    LKE_W_PAIR 1, 1, .Lw_take, .Lw_first_binder
.Lw_first_binder:
    lea rax, [rip + .Lw_take]
    mov [rsp + 80], rax

    # Two lambdas or two foralls, x and y with counters, binders and round in xmm0 and xmm1: first their domains, a pair
    # of its own, then, under one binder more, the bodies, which are the same pair still; then on to [rsp + 80].
.Lw_binder:
    mov eax, [r8 + rcx*8 + {o_tag}]
    LKE_W_SHAPED .Lw_binder_two
    jne .Lw_binder_two
    jmp qword ptr [rsp + 80]
.Lw_binder_two:
    vmovdqu [rsp + 96], xmm0
    vmovdqu [rsp + 112], xmm1
    mov ecx, [r8 + rcx*8 + {o_a}]
    mov edx, [r8 + rdx*8 + {o_a}]
    cmp ecx, edx
    je .Lw_domain_same
.Lw_domain:
    cmp dword ptr [rip + {walk} + {pairs}], {most}
    jae .Lw_no
    cmp byte ptr [r8 + rcx*8 + {o_tag}], {bvar}
    je .Lw_domain_x
    vpinsrd xmm0, xmm0, ecx, 0
.Lw_domain_y:
    cmp byte ptr [r8 + rdx*8 + {o_tag}], {bvar}
    je .Lw_domain_look
    vpinsrd xmm0, xmm0, edx, 2
.Lw_domain_pair:
    LKE_W_PAIR 1, 0, .Lw_body, .Lw_domain_binder
.Lw_domain_x:
    LKE_W_LOOK rcx, ecx, 100, 116
    vpinsrq xmm0, xmm0, rcx, 0
    mov ecx, ecx
    cmp byte ptr [r8 + rcx*8 + {o_tag}], {bvar}
    je .Lw_binder_plain
    vpxor xmm2, xmm2, xmm2
    vpblendd xmm1, xmm1, xmm2, 2
    jmp .Lw_domain_y
.Lw_domain_look:
    LKE_W_LOOK rdx, edx, 108, 112
    vpinsrq xmm0, xmm0, rdx, 1
    mov edx, edx
    cmp byte ptr [r8 + rdx*8 + {o_tag}], {bvar}
    je .Lw_binder_plain
    vpxor xmm2, xmm2, xmm2
    vpblendd xmm1, xmm1, xmm2, 1
    jmp .Lw_domain_pair
.Lw_domain_same:
    # one node: closed and without levels, or in one environment under as many binders
    test dword ptr [r8 + rcx*8 + {o_range}], {open}
    jz .Lw_body
    mov eax, [rsp + 100]
    cmp eax, [rsp + 108]
    jne .Lw_domain
    mov eax, [rsp + 112]
    cmp eax, [rsp + 116]
    jne .Lw_domain
.Lw_body:
    # no counter runs over: none is above the number of all binders open
    cmp dword ptr [rsp + 124], {locals}
    jae .Lw_no
    vmovdqu xmm0, [rsp + 96]
    vmovdqu xmm1, [rsp + 112]
    vpaddd xmm1, xmm1, [rip + {binder}]
    vpinsrd xmm1, xmm1, dword ptr [rip + {walk} + {round}], 2
    vmovdqu [rsp + 112], xmm1
    mov ecx, [rsp + 96]
    mov edx, [rsp + 104]
    mov ecx, [r8 + rcx*8 + {o_b}]
    mov edx, [r8 + rdx*8 + {o_b}]
    vpinsrd xmm0, xmm0, ecx, 0
    vpinsrd xmm0, xmm0, edx, 2
    vmovdqu [rsp + 96], xmm0
    cmp byte ptr [r8 + rcx*8 + {o_tag}], {bvar}
    je .Lw_body_x
.Lw_body_y:
    cmp byte ptr [r8 + rdx*8 + {o_tag}], {bvar}
    je .Lw_body_look
.Lw_body_pair:
    cmp ecx, edx
    je .Lw_body_same
.Lw_body_begin:
    LKE_W_PAIR 1, 0, .Lw_body_done, .Lw_binder, 1
.Lw_body_done:
    jmp qword ptr [rsp + 80]
.Lw_body_same:
    # one node in one environment under as many binders
    vpshufd xmm2, xmm0, 0x4e
    vpcmpeqq xmm2, xmm2, xmm0
    vpshufd xmm4, xmm1, 0xe1
    vpcmpeqd xmm4, xmm4, xmm1
    vmovq rax, xmm2
    vmovq rsi, xmm4
    and rax, rsi
    inc rax
    jz .Lw_body_done
    jmp .Lw_body_begin
.Lw_body_x:
    LKE_W_LOOK rcx, ecx, 100, 116
    vpinsrq xmm0, xmm0, rcx, 0
    mov ecx, ecx
    cmp byte ptr [r8 + rcx*8 + {o_tag}], {bvar}
    je .Lw_binder_plain
    vpxor xmm2, xmm2, xmm2
    vpblendd xmm1, xmm1, xmm2, 2
    jmp .Lw_body_y
.Lw_body_look:
    LKE_W_LOOK rdx, edx, 108, 112
    vpinsrq xmm0, xmm0, rdx, 1
    mov edx, edx
    cmp byte ptr [r8 + rdx*8 + {o_tag}], {bvar}
    je .Lw_binder_plain
    vpxor xmm2, xmm2, xmm2
    vpblendd xmm1, xmm1, xmm2, 1
    jmp .Lw_body_pair
    # the domain is a binder itself: the plain version
.Lw_domain_binder:
    LKE_W_ODD .Lw_body, {w_pair}
    # a variable whose slot holds a variable: the two binders, or their bodies, from the beginning
.Lw_binder_plain:
    vmovdqu xmm0, [rsp + 96]
    vmovdqu xmm1, [rsp + 112]
    LKE_W_ODD .Lw_body_done, {w_look}
    # the loop without proofs and without a rest: its end falls into .Lw_take
    .p2align 5
.Lw_gen2:
    LKE_W_ARGS 2
.Lw_take:
    cmp r14, [rsp + 48]
    je .Lw_yes
    sub r14, 48
.Lw_popped:
    cmp dword ptr [rip + {walk} + {pairs}], {most}
    ja .Lw_no
    vmovdqu ymm1, [r14 + 16]
    vmovdqu ymm3, [r14]
    mov ebx, [r14]
    mov ebp, [r14 + 8]
    mov eax, [r14 + 4]
    mov esi, [r14 + 12]
    mov r9d, [r11 + rax*8 + {envs} + {o_off}]
    add r9d, [r11 + rax*8 + {envs} + {o_len}]
    mov r10d, [r11 + rsi*8 + {envs} + {o_off}]
    add r10d, [r11 + rsi*8 + {envs} + {o_len}]
    mov r15, [r14 + 40]
    vptest ymm1, [rip + {others}]
    jnz .Lw_others
    vpinsrd xmm1, xmm1, dword ptr [rip + {walk} + {round}], 2
    LKE_W_ARGS 0
.Lw_others:
    # A proof bit alone needs no local-binder machinery. REST still
    # requires the general loop, even if both counters are zero.
    vmovq rax, xmm1
    test rax, rax
    jnz .Lw_bound
    bt r15, 32
    jc .Lw_bound
    mov rsi, [r14 + 32]
    vpinsrd xmm1, xmm1, dword ptr [rip + {walk} + {round}], 2
    jmp .Lw_masked
.Lw_bound:
    # the loop with binders reads k, l and the binders from [rsp] (LKE_W_VAR)
    vmovdqu [rsp], ymm3
    add r9d, [r14 + 20]
    add r10d, [r14 + 16]
    lea r9, [r11 + r9*8 - 8]
    lea r10, [r11 + r10*8 - 8]
    vpinsrd xmm5, xmm1, dword ptr [rip + {walk} + {round}], 2
    # no proof and no rest: the loop without them (`kl` is not 0, or the item was of the first loop)
    vptest ymm1, [rip + {proofs}]
    jz .Lw_gen2
.Lw_gen1:
    # the last argument's bit on top; 65 arguments and more have no bits
    mov [rsp + 40], r15
    mov eax, r15d
    neg eax
    shlx rax, [r14 + 32], rax
.Lw_bound_mask:
    mov [rsp + 32], rax
    LKE_W_ARGS 1
    # The first pair of a comparison that is two spines of one constant: the registers are set as `.Lw_take` leaves
    # them, without writing the item at [r14] and reading it back (conditions 55, 56, 58). rsi: the proofs.
.Lw_first_args:
    movzx r15d, byte ptr [r8 + rcx*8 + {o_nargs}]
    vinserti128 ymm3, ymm0, xmm1, 1
    mov ebx, ecx
    mov ebp, edx
    vpextrd eax, xmm0, 1
    vpextrd r12d, xmm0, 3
    mov r9d, [r11 + rax*8 + {envs} + {o_off}]
    mov r10d, [r11 + r12*8 + {envs} + {o_off}]
    add r9d, [r11 + rax*8 + {envs} + {o_len}]
    add r10d, [r11 + r12*8 + {envs} + {o_len}]
    # the first pair is pushed by the machine code: n has no REST; gen 0 iff kl == 0 and no proof. The round of
    # xmm1 is the round of now (no Rust call since flow_eq; f_shape does not change it).
    vmovq rax, xmm1
    or rax, rsi
    jnz .Lw_first_others
    LKE_W_ARGS 0
.Lw_first_others:
    vmovq rax, xmm1
    test rax, rax
    jz .Lw_masked
    vmovdqu [rsp], ymm3
    vpextrd eax, xmm1, 1
    add r9d, eax
    vpextrd eax, xmm1, 0
    add r10d, eax
    lea r9, [r11 + r9*8 - 8]
    lea r10, [r11 + r10*8 - 8]
    vpinsrd xmm5, xmm1, dword ptr [rip + {walk} + {round}], 2
    mov [rsp + 40], r15
    mov eax, r15d
    neg eax
    shlx rax, rsi, rax
    jmp .Lw_bound_mask
.Lw_masked:
    # Both counters zero and no REST. Preserve the proof mask across
    # nested calls just as in gen 1, but keep the pair in ymm3 and the
    # current counters and round in xmm1 as in gen 0.
    mov eax, r15d
    neg eax
    shlx rax, rsi, rax
    mov [rsp + 32], rax
    LKE_W_ARGS 0, 1
.Lw_yes:
    mov eax, 1
    jmp .Lw_out
.Lw_no:
    xor eax, eax
.Lw_out:
    vzeroupper
    add rsp, 280
    pop rbp
    pop rbx
    ret
    # `f_shape`. Both words are made already: here, with or without binders passed; else in Rust.
    # A word of SH is made by `make`/`look_up` only (`one_shape`), which `f_shape` calls after its checks of F_WIDE and
    # of the count of variables (1..=VARS, equal on both sides); the shape key holds the places of each child's
    # variables among the node's, so equal made words have no F_WIDE and the same count: those checks are not asked again.
    .p2align 5
.Lw_shape:
    movabs rsi, {shapes}
    mov r12d, [rsi + rcx]
    mov r13d, [rsi + rdx]
    cmp r12d, r13d
    jne .Lw_shape_two
    test r12d, r12d
    jz .Lw_shape_rust
    # one shape: the levels of the two environments, where the nodes have some
    vpextrd eax, xmm0, 1
    vpextrd esi, xmm0, 3
    test byte ptr [r8 + rcx*8 + {o_flags}], {f_lp}
    jz 2f
    mov r12d, [r11 + rax*8 + {envs} + {o_ls}]
    cmp r12d, [r11 + rsi*8 + {envs} + {o_ls}]
    jne .Lw_shape_no
    # and variable for variable, in the order of the masks, which have as many bits
2:  mov r12d, [r11 + rax*8 + {envs} + {o_off}]
    add r12d, [r11 + rax*8 + {envs} + {o_len}]
    mov r13d, [r11 + rsi*8 + {envs} + {o_off}]
    add r13d, [r11 + rsi*8 + {envs} + {o_len}]
    mov rax, [r8 + rcx*8]
    mov rsi, [r8 + rdx*8]
    vmovq rdx, xmm1
    test rdx, rdx
    jnz .Lw_shape_binders
    lea r12, [r11 + r12*8 - 8]
    lea r13, [r11 + r13*8 - 8]
    .p2align 4
.Lw_shape_slots:
    tzcnt rcx, rax
    tzcnt rdx, rsi
    neg rcx
    neg rdx
    mov rcx, [r12 + rcx*8]
    cmp rcx, [r13 + rdx*8]
    jne .Lw_shape_no
    blsr rsi, rsi
    blsr rax, rax
    jnz .Lw_shape_slots
    ret
    # binders passed: k in the high half of xmm1's low word, l in its low half, t_hi in the high half of its high word.
    # Variable i < k is a binder of the comparison: node 0, environment (t_hi - 1 - i); else the slot at r12 - 8 i.
.Lw_shape_binders:
    mov [rsp - 8], rdx
    shr rdx, 32
    add r12d, edx
    mov edx, [rsp - 8]
    add r13d, edx
    vpextrq rdx, xmm1, 1
    shr rdx, 32
    mov [rsp - 16], edx
    lea r12, [r11 + r12*8 - 8]
    lea r13, [r11 + r13*8 - 8]
    # no variable of either mask is a binder: the loop of the no-binder case
    mov ecx, [rsp - 4]
    cmp ecx, 64
    jae .Lb_any
    bzhi rdx, rax, rcx
    jnz .Lb_any
    mov ecx, [rsp - 8]
    cmp ecx, 64
    jae .Lb_any
    bzhi rdx, rsi, rcx
    jz .Lw_shape_slots
    .p2align 4
.Lb_any:
    tzcnt rcx, rax
    tzcnt rdx, rsi
    cmp ecx, [rsp - 4]
    jb .Lb_slow
    cmp edx, [rsp - 8]
    jb .Lb_slow
    neg rcx
    neg rdx
    mov rcx, [r12 + rcx*8]
    cmp rcx, [r13 + rdx*8]
    jne .Lw_shape_no
.Lb_next:
    blsr rsi, rsi
    blsr rax, rax
    jnz .Lb_any
    ret
.Lb_slow:
    cmp ecx, [rsp - 4]
    jb 1f
    neg rcx
    mov rcx, [r12 + rcx*8]
    jmp 2f
1:  not ecx
    add ecx, [rsp - 16]
    shl rcx, 32
2:  cmp edx, [rsp - 8]
    jb 3f
    neg rdx
    mov rdx, [r13 + rdx*8]
    jmp 4f
3:  not edx
    add edx, [rsp - 16]
    shl rdx, 32
4:  cmp rcx, rdx
    jne .Lw_shape_no
    jmp .Lb_next
.Lw_shape_two:
    # two shapes, or a word that is not made yet
    test r12d, r12d
    jz .Lw_shape_rust
    test r13d, r13d
    jz .Lw_shape_rust
.Lw_shape_no:
    vmovd ecx, xmm0
    vpextrd edx, xmm0, 2
    # no zero: the tag stands in it
    mov eax, [r8 + rcx*8 + {o_tag}]
    test eax, eax
    ret
.Lw_shape_rust:
    sub rsp, 104
    vmovdqu [rsp], xmm0
    vmovdqu [rsp + 16], xmm1
    vmovdqu [rsp + 32], ymm3
    vmovdqu [rsp + 64], xmm5
    mov [rsp + 80], r9
    mov [rsp + 88], r10
    mov rdi, [rsp + 112 + 56]
    vmovq rsi, xmm0
    vpextrq rdx, xmm0, 1
    vmovq rcx, xmm1
    vpextrq r8, xmm1, 1
    vzeroupper
    call {f_shape}
    LKE_W_SAME
    vmovdqu xmm0, [rsp]
    vmovdqu xmm1, [rsp + 16]
    vmovdqu ymm3, [rsp + 32]
    vmovdqu xmm5, [rsp + 64]
    mov r9, [rsp + 80]
    mov r10, [rsp + 88]
    add rsp, 104
    test al, al
    jz .Lw_shape_no
    cmp eax, eax
    ret
    .size lke_w_first, . - lke_w_first
    .globl lke_w_loop
    .type lke_w_loop, @function
    .p2align 4
lke_w_loop:
    # the C convention: r12-r15 saved here, then the same frame as `lke_w_first`
    push r12
    push r13
    push r14
    push r15
    sub rsp, 8
    call .Lw_loop_body
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    ret
.Lw_loop_body:
    LKE_W_ENTER
    mov [rsp + 48], rdx
    mov r14, rsi
    LKE_W_SAME
    jmp .Lw_take
    .size lke_w_loop, . - lke_w_loop
",
    nodes = const BASE, slots = const SLOTS_AT, infos = const HEAP_END, envs = const ENVS_AT - SLOTS_AT,
    walk = sym WALK, pairs = const W_PAIRS, round = const offset_of!(Walk, round), memo = const offset_of!(Walk, memo),
    locals = const LOCALS as i32, flow = sym FLOW, items = const offset_of!(Flow, items), cur = const offset_of!(Flow, cur), room = const ROOM, most = const PAIRS,
    others = sym OTHERS, proofs = sym PROOFS, mult = sym MULT, list_bits = const crate::level::LIST_BITS,
    w_pair = sym lke_w_pair, w_slow = sym lke_w_slow, sp = const offset_of!(Flow, sp), sort = const SORT,
    w_again = sym lke_w_again, w_look = sym lke_w_look, seen = const offset_of!(Walk, seen), found = const offset_of!(Walk, found),
    nf = const offset_of!(Walk, nf), wait = const WAIT, seen_bits = const SEEN_BITS, binder = sym BINDER, w_rest = sym lke_w_rest,
    o_tag = const TAG, o_flags = const FLAGS, o_nargs = const NARGS, o_range = const FACTS, o_head = const HEAD, o_a = const A,
    o_b = const B, o_ls = const offset_of!(Env, ls), o_off = const offset_of!(Env, off), o_len = const offset_of!(Env, len),
    o_seen = const offset_of!(Info, seen), o_pmask = const offset_of!(Info, pmask), s_tele = const S_TELE,
    app = const APP, const_ = const CONST, bvar = const BVAR, let_ = const LET, cell = const CELL, lam = const LAM, pi = const PI,
    f_lp = const F_LP, f_wide = const F_WIDE, chain_len = const offset_of!(Kernel, cl) + offset_of!(Clos, chain), chain = const CHAIN_AT - SLOTS_AT,
    cells = const CELLS_AT - SLOTS_AT, o_node = const offset_of!(Cell, node),
    many = const ((0xff & !(NARGS_64 as u32 - 1)) << 16), open = const OPEN, work = const WORK, kw = const KW,
    f_shape = sym Kernel::f_shape, shapes = const crate::shape::SH_AT, least = const LEAST,
    trace = const cfg!(any(audit, flow_trace)) as u32, remember = const REMEMBER, memo_last = const MEMO - 1,
    head_bits = const HEADS_BITS, heads = sym LKE_W_HEADS, mask = sym HEADS_MASK,
    o_stop = const offset_of!(Kernel, cl) + offset_of!(Clos, stop), o_etop = const offset_of!(Kernel, cl) + offset_of!(Clos, etop),
    slots_max = const SLOTS_MAX as u32, depth = const DEPTH as u32, envs_max_eu = const ENVS_MAX as u32 * EU,
    mask_bits = const crate::heap::MASK_BITS, nargs_64 = const NARGS_64, o_cell = const offset_of!(Rec, cell),
    o_val = const offset_of!(Cell, val),
);
