//! The walk's visit of an application, and of a lambda or `let` that has its type at hand, in machine code. It does
//! what `app` and `has_type_under` in `walk.rs` do, check for check and in the same order; the build `--cfg plainapp`
//! runs those instead. The audit build asks its judges while it runs those, and then walks each term twice more, by
//! those and by this: the answer, the questions in their order and the stamps must be the same (`walk_both.rs`).
//!
//! A visit goes down the spine. At each step the argument is walked at its turn, before the function further in is
//! stamped, and its check is found settled (`F_ARG`), or made by the one-sided program of a variable, or left open;
//! the open ones lie on the machine's stack, the innermost on top, and are made when the head is reached. A visit
//! inside a visit is a call that saves two words. `LET`, `PROJ` and all that is rare go to Rust.
//!
//! Registers: r15 the nodes, r12 the stamps, r13 the place of the innermost cell in `DOWN_AT`, r14 the kernel, rbx the application
//! at hand, rbp the frame: [rbp] the frame before (0: the first), below it the open applications. At a step: rcx the
//! argument, eax its last word (tag, flags). A node is its id, and its record is [r15 + 8 id], its stamp [r12 + id];
//! the environment e is [ENVS + 8 e].
//!
//! What it rests on; the audit build asks 1 at every node it stamps, in `key` (walk.rs):
//! 1. No test that a variable is bound: as in `key`. The mask is 0 just where the range is 0 (`facts` in heap.rs).
//!    The type of an application is known only where that of its function is, and is a function type. The type of a
//!    variable stands beside the chain, written with the chain.
//! 2. A constant's word in `STAMPS` belongs to `pair`: no node with a tag up to CONST is stamped here; `see_c` does
//!    those.
//! 3. The one-sided program (`one1` in pair_one.rs with Z false) reads the same tables and gives the same answer; the
//!    audit build asks both (`one_sided`), wrong questions too.
//! 4. The stack is asked at every visit and at every open argument; Rust's functions get it aligned.
use super::*;
use crate::clo::{Clos, CELLS_AT, CHAIN_AT, DOMS_AT, DOWN_AT, ENVS_AT, ENVS_MAX, KIDS_AT, SLOTS_AT, SLOTS_MAX};
use crate::pair::one::*;
use std::mem::offset_of;

extern "C" {
    /// None: n's spine holds.
    pub(super) fn lke_app(k: *mut Kernel, n: u32, top: *const u32) -> Bad;
    /// None: n, a lambda or a `let`, has the type t, a node and its environment.
    pub(super) fn lke_under(k: *mut Kernel, n: u32, top: *const u32, t: u64) -> Bad;
    /// The program of the domain a of f, for the type t read e further in: 0 no, 1 yes, 2 not to be had here.
    pub fn lke_one(k: *mut Kernel, f: u32, a: u32, t: u32, e: u32) -> u32;
    /// The places of the handlers of threaded programs (`lke_a_th` in the machine code).
    static lke_a_th: [u32; 29];
}
/// The handlers of threaded programs: the segment kinds, the end, and the words of each mode (down the spine, the rest
/// word, a binder's body, its type): argument k, this node, skip, cell, variable below binders, pattern with levels.
pub(crate) const TH_FULL: usize = 0;
pub(crate) const TH_REST: usize = 1;
pub(crate) const TH_VARSEG: usize = 2;
pub(crate) const TH_BIND: usize = 3;
pub(crate) const TH_YES: usize = 4;
pub(crate) const TH_S: usize = 5;
pub(crate) const TH_R: usize = 11;
pub(crate) const TH_B1: usize = 17;
pub(crate) const TH_B2: usize = 23;
/// The place of handler i, for the compiler of programs (`one_words`).
#[inline(always)]
pub(crate) unsafe fn th(i: usize) -> u32 {
    lke_a_th[i]
}
type Bad = Option<Box<Stop>>;
/// What the arguments of one spine share, on the machine's stack: `Spine`, then (next free slot, next free environment)
/// as they were at the begin, the same after the last thing that has to stay, and of the type wanted its environment
/// (the upper word; its node and the type that is there stay in rdx and rax).
const F_MARK: usize = std::mem::size_of::<Spine>();
const F_CUR: usize = F_MARK + 8;
const F_WANT: usize = F_MARK + 16;
const FRAME: usize = F_MARK + 24;
#[inline(always)]
fn bad(r: W<()>) -> Bad {
    r.err()
}
/// The argument of m, with all that the short way below leaves out; it is walked here if it was not. `last`: the
/// outermost open application of the spine.
#[inline(never)]
unsafe extern "C" fn argument_c(k: *mut Kernel, last: u32, m: u32, s: *mut Spine) -> Bad {
    let k = the_kernel(k);
    // an argument takes the 160 bytes that this and `argument_at` took when they were two functions
    room!(4);
    bad(k.argument_at(last, m, &mut *s))
}
#[inline(never)]
extern "C" fn equal_c(k: *mut Kernel, x: u64, y: u64) -> Bad {
    let k = the_kernel(k);
    bad(k.equal_slow(x, y))
}
fn closure(t: u64) -> Cl {
    cl(t as u32, (t >> 32) as u32)
}
#[inline(never)]
extern "C" fn fits_c(k: *mut Kernel, n: u32, t: u64) -> Bad {
    let k = the_kernel(k);
    bad(k.fits(n, closure(t)))
}
/// t becomes the function type it is.
#[inline(never)]
unsafe extern "C" fn to_pi_c(k: *mut Kernel, t: *mut u64) -> Bad {
    let k = the_kernel(k);
    match k.to_pi(closure(*t)) {
        Ok(Some(p)) => {
            *t = two(p.n, p.e);
            None
        }
        Ok(None) => bad(no("a lambda where no function is wanted")),
        Err(e) => Some(e),
    }
}
#[inline(never)]
extern "C" fn is_type_c(k: *mut Kernel, n: u32) -> Bad {
    let k = the_kernel(k);
    bad(k.is_type(n))
}
#[inline(never)]
extern "C" fn push_c(k: *mut Kernel, dom: u32) {
    let k = the_kernel(k);
    k.cl.push(dom, 0);
}
/// The cell (dom, 0, next); the caller has looked in `KIDS` and missed, and writes the chain itself.
#[inline(never)]
extern "C" fn intern_c(k: *mut Kernel, dom: u32, next: u32) -> u32 {
    let k = the_kernel(k);
    k.cl.intern_c(dom, next)
}
/// The environment e with the innermost variable of the context as its new variable 0; `etop0`: what was free when the
/// frame that asks began.
#[inline(never)]
extern "C" fn extend_c(k: *mut Kernel, e: u32, etop0: u32) -> u32 {
    let k = the_kernel(k);
    let d = k.cl.chain.len() - 1;
    k.under_own(e, d, e >= etop0)
}
/// A `let` that has its type at hand: its variable is open afterwards.
#[inline(never)]
extern "C" fn let_c(k: *mut Kernel, n: u32) -> Bad {
    let k = the_kernel(k);
    bad(k.under_let(n, nd(n)))
}
#[inline(never)]
extern "C" fn enter_c(k: *mut Kernel, n: u32) -> Bad {
    let k = the_kernel(k);
    bad(k.enter(n, nd(n)))
}
#[inline(never)]
extern "C" fn see_c(k: *mut Kernel, n: u32) -> Bad {
    let k = the_kernel(k);
    bad(k.see(n))
}
extern "C" fn deep_c() -> Bad {
    Some(Stop::Decline("too deep".into()).into())
}
/// n was found well typed under the stamp `old` and has the stamp `new` now. True: it need not be walked again (the
/// end of `fresh`).
#[inline(never)]
extern "C" fn moved_c(k: *mut Kernel, n: u32, old: u32, new: u32) -> bool {
    let k = the_kernel(k);
    let r = nd(n);
    moved_trace(old, new);
    if r.flags & F_WIDE != 0 {
        return far_new_c(k, n);
    }
    k.moved_at(r, old, new)
}
/// The way out of `moved_c` for a node with F_WIDE, out of line so that the common way has no frame.
#[cold]
#[inline(never)]
extern "C" fn far_new_c(k: *mut Kernel, n: u32) -> bool {
    !the_kernel(k).far_new(n)
}
#[cfg(alike_attack)]
extern "C" fn least_c(n: u32) -> bool {
    crate::alike::least(n)
}
#[cfg(not(alike_attack))]
use deep_c as least_c;
/// The whole question about the variable that n's argument is.
#[inline(never)]
extern "C" fn var_c(k: *mut Kernel, n: u32) -> bool {
    let k = the_kernel(k);
    let r = nd(n);
    k.pair_var(r, nd(r.b).a)
}
/// The program said no: the variable's type seen through definitions.
#[inline(never)]
extern "C" fn again_c(k: *mut Kernel, n: u32) -> bool {
    let k = the_kernel(k);
    let r = nd(n);
    let i = nd(r.b).a;
    let t = k.cl.cells[k.cl.chain.var(i) as usize].dom;
    unsafe { k.one_again::<false>(r.a, nd(nd(r.a).c).a, t, i + 1) }
}
#[inline(never)]
unsafe extern "C" fn env_c(k: *mut Kernel, z: *mut M4, key: u64, l: u32, env: u32, m: u32) -> bool {
    let k = the_kernel(k);
    k.one_env(z, key, l, env, m)
}
#[inline(never)]
unsafe extern "C" fn closed_c(k: *mut Kernel, p: u32, env: u32, t: u32) -> bool {
    let k = the_kernel(k);
    k.one_closed(p, env, t)
}
unsafe extern "C" fn lift_c(z: *mut M4, c: u32, t: u32, e: u32, d: u32) -> bool {
    lift_slow(z, c, t, e, d)
}
/// `lift` with a shift from 1, below d binders.
unsafe extern "C" fn under_c(c: u32, t: u32, e: u32, d: u32) -> bool {
    lift::<false>(c, t, e, d)
}

std::arch::global_asm!(
    r#"
    # a call where nobody knows how the stack lies. The frames of `.Largs` and `.Lwith` lie at 16, there it is `call`
.macro LKE_A_CALL f
    push rsp
    push qword ptr [rsp]
    and rsp, -16
    call \f
    mov rsp, [rsp + 8]
.endm
.macro LKE_A_SAVE
    push rax
    push rcx
    push rsi
    push rdi
    push r8
    push r10
.endm
    # and the answer al, into the flags
.macro LKE_A_BACK
    pop r10
    pop r8
    pop rdi
    pop rsi
    pop rcx
    test al, al
    pop rax
.endm
    # the levels: r11 those of the pattern and, above, the head's number; edx those of the node. Lost: r9. Rust does what
    # the memo does not know. Equal numbers without parameters are not asked for before: the memo and Rust say yes too
.macro LKE_A_LEV yes no
    xor r9d, r9d
    crc32 r9, r11
    and r9d, {mmask}
    shl r9d, 4
    cmp [{ENVM} + r9], r11
    jne 7f
    cmp [{ENVM} + r9 + 8], edx
    je \yes
7:  LKE_A_SAVE
    lea rsi, [{ENVM} + r9]
    mov ecx, r11d
    mov r8, r11
    shr r8, 32
    mov r9d, edx
    mov rdx, r11
    mov rdi, r14
    LKE_A_CALL {env_c}
    LKE_A_BACK
    jnz \yes
    jmp \no
.endm
    # The one-sided program. rdi f, r9d the domain, r8d the type, esi by how much its variables move (from 1)
.macro LKE_A_ONE yes no none
    imul eax, r9d, {domains}
    shr eax, {pshift}
    cmp [{PROG} + rax*8], r9d
    jne .Lprobe\@
.Lprog\@:
    mov edx, [{PROG} + rax*8 + 4]
    movzx eax, byte ptr [{OC} + rdx*4]
    mov r11d, [{OC} + rdx*4 + 4]
    jmp qword ptr [.Lkinds\@ + rax*8]
.Lprobe\@:
    cmp dword ptr [{PROG} + rax*8], 0
    je \none
    inc eax
    and eax, {pmask}
    cmp [{PROG} + rax*8], r9d
    jne .Lprobe\@
    jmp .Lprog\@
.pushsection .rodata.lke_app, "a", @progbits
    .balign 8
.Lkinds\@:
    .quad \none, .Lid\@, .Lvar\@, .Lonly\@, .Lgen\@, .Lcon\@, .Lsort\@, .Llev\@, \no
.Lways\@:
    .quad \yes, \no
.Largs\@:
    .quad .Largs\@_0
    .irp j, 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64
    .quad .Largs\@_\j
    .endr
.popsection
.Lid\@:
    cmp r8d, r11d
    je \yes
    jmp \no
    # a constant with levels, a sort: r11d the pattern's levels
.Lcon\@:
    mov ecx, r8d
    cmp byte ptr [r15 + rcx*8 + {o_tag}], {const_}
    jne \no
    cmp [r15 + rcx*8 + 8], r11d
    jne \no
    mov r11d, [{OC} + rdx*4 + 8]
    mov edx, [r15 + rcx*8 + 12]
    jmp 1f
.Lsort\@:
    mov ecx, r8d
    cmp byte ptr [r15 + rcx*8 + {o_tag}], {sort}
    jne \no
    mov edx, [r15 + rcx*8 + 8]
1:  mov ecx, [r15 + rdi*8 + {o_head}]
    mov ecx, [r12 + rcx]
    shl rcx, 32
    or r11, rcx
    LKE_A_LEV \yes \no
    # any closed pattern with levels: only what the memo knows, Rust does the rest
.Llev\@:
    mov ecx, [r15 + rdi*8 + {o_head}]
    mov ecx, [r12 + rcx]
    shl rcx, 32
    or rcx, r11
    xor eax, eax
    crc32 rax, rcx
    and eax, {lmask}
    shl eax, 4
    cmp [{LEVM} + rax], rcx
    jne \none
    cmp [{LEVM} + rax + 8], r8d
    je \yes
    jmp \none
    # one constant with one argument, a variable of the domain
.Lonly\@:
    mov eax, r8d
    mov ecx, [r15 + rax*8 + {o_tag}]
    and ecx, {sig}
    cmp ecx, r11d
    jne \no
    mov ecx, [r15 + rax*8 + {o_head}]
    mov r9d, [r15 + rcx*8 + 8]
    cmp r9d, [{OC} + rdx*4 + 8]
    jne \no
    cmp byte ptr [r15 + rcx*8 + {o_tag}], {const_}
    jne \no
    mov r8d, [r15 + rax*8 + 12]
    mov r11d, [{OC} + rdx*4 + 12]
    mov eax, [{OC} + rdx*4 + 16]
    mov edx, [r15 + rcx*8 + 12]
    mov ecx, [r15 + rdi*8 + {o_head}]
    mov ecx, [r12 + rcx]
    shl rcx, 32
    or r11, rcx
    LKE_A_LEV .Lonlyarg\@ \no
.Lonlyarg\@:
    mov r11d, eax
    # the argument r11d of f, from the end, against r8d
.Lvar\@:
    mov eax, edi
    test r11d, r11d
    jz 2f
1:  mov eax, [r15 + rax*8 + 8]
    dec r11d
    jnz 1b
2:  mov ecx, [r15 + rax*8 + 12]
    mov eax, r8d
    cmp byte ptr [r15 + rax*8 + {o_tag}], {bvar}
    jne 3f
    mov eax, [r15 + rax*8 + 8]
    add eax, esi
    # no test against BVS: below it (asserted below)
    cmp ecx, [{BV} + rax*4]
    je \yes
    jmp \no
3:  cmp word ptr [r15 + rax*8 + {o_range}], 0
    jne 4f
    cmp ecx, r8d
    je \yes
    jmp \no
4:  lea edx, [rsi + 8192]
    cmp edx, 16384
    jae \no
    mov r9, r8
    shl r9, 32
    or r9, rcx
    mov eax, edx
    crc32 rax, r9
    and eax, {mmask}
    shl eax, 4
    cmp [{LIFM} + rax], r9
    jne 5f
    cmp [{LIFM} + rax + 8], edx
    je \yes
5:  lea rdi, [{LIFM} + rax]
    mov edx, r8d
    mov eax, esi
    mov esi, ecx
    mov ecx, eax
    xor r8d, r8d
    LKE_A_CALL {lift_c}
    test al, al
    jnz \yes
    jmp \no
    # segments: the words are threaded, each with the place of its handler (.Lt_* below)
.Lgen\@:
    mov [{CELLS} + 4*{top}], r8d
    mov eax, [r15 + rdi*8 + {o_head}]
    mov r8d, [r12 + rax]
    shl r8, 32
    # BV + 4 e, once a program; rsi the program's first word
    lea r10d, [{BV} + rsi*4]
    lea rsi, [{OC} + rdx*4 + 4]
    movzx ecx, byte ptr [rsi - 3]
    # the first rcx arguments of f from the end, at most 64, to the cells from 0 on: the last rcx of these copies
    lea rdx, [{CELLS} + rcx*4 - 256]
    jmp qword ptr [.Largs\@ + rcx*8]
    .irp j, 64,63,62,61,60,59,58,57,56,55,54,53,52,51,50,49,48,47,46,45,44,43,42,41,40,39,38,37,36,35,34,33,32,31,30,29,28,27,26,25,24,23,22,21,20,19,18,17,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1
.Largs\@_\j:
    mov r9d, [r15 + rdi*8 + 12]
    mov edi, [r15 + rdi*8 + 8]
    mov [rdx + 256 - 4*\j], r9d
    .endr
.Largs\@_0:
    # the handlers are there once and this text more than once: rdi says where its yes and its no lie
    mov edi, offset .Lways\@
    lodsd
    jmp rax
.endm
    # is the node \n (a register) stamped with this context? edx the stamp it should have
.macro LKE_A_STAMP n closed same
    # Keep the lowest loose variable in r11 until LKE_A_COPY.
    tzcnt r11, qword ptr [r15 + \n*8]
    jc \closed
    mov edx, [r13 + r11*4]
    cmp edx, [r12 + \n]
    je \same
.endm
    # the audit build notes the node \n (a register, not r10 or r11) and the stamp it has, before it gets another one. The
    # flags stay
.macro LKE_A_KEEP n
.if {both}
    push r10
    push r11
    mov r10, [rip + LKE_V_NEXT]
    mov r11d, [r12 + \n]
    mov [r10], \n
    mov [r10 + 4], r11d
    lea r10, [r10 + 8]
    mov [rip + LKE_V_NEXT], r10
    pop r11
    pop r10
.endif
.endm
    # it is not: it gets the stamp edx; esi the one it had. The flags stay
.macro LKE_A_MARK n
    LKE_A_KEEP \n
    mov esi, [r12 + \n]
    mov [r12 + \n], edx
.endm
    # the next term of the chain: rbx the body, r9d/r10d the type it must have; the loop's head again
.macro LKE_A_NEXT
    mov eax, [r15 + rbx*8 + {o_tag}]
    cmp al, {lam}
    jne .Lubody
    cmp byte ptr [r15 + r9*8 + {o_tag}], {pi}
    jne .Lutopi
.endm
    # have=1: a variable result may instead be resolved to its argument in rax
    # and the context in r10d, for the immediately following comparison.
    # Otherwise rsi is an application of known type and r10d its arguments, read in the
    # context, as an environment (`spine_env`). Nothing is changed before \slow. The slots lie as `new_env` lays them;
    # a variable of the context is looked up at once. rax and rdx are left alone (the callers keep the types at hand in
    # them); rdi is the scratch and the node of a slot. The count is a byte, saturated at NARGS_MAX (255; 4 in the
    # narrow build: "that many or more", the plain version counts it exactly): the table has a place for every byte and
    # sends the counts below NARGS_MAX to .Lwrite, the others to .Lover, which hands over before anything is written
.macro LKE_A_SPINE slow have=0
    movzx ecx, byte ptr [r15 + rsi*8 + {o_nargs}]
    mov edi, [r15 + rsi*8 + {o_head}]
    mov r8d, [r12 + rdi]
    # the shift sets the zero flag: record 0 (nobody knows) goes to .Lnolev
    shl r8, 7
    jz .Lnolev\@
    mov r8d, [{HEADS} + r8 + 96]
.Llev\@:
    mov r9d, [r14 + {stop}]
    mov r10d, [r14 + {stop} + 4]
    lea r11d, [r9 + rcx]
    cmp r11d, {slots_end}
    ja \slow
    cmp r10d, {envs_end} - {eu}
    ja \slow
    jmp qword ptr [.Lslots\@ + rcx*8]
.pushsection .rodata.lke_app, "a", @progbits
    .balign 8
.Lslots\@:
    .quad .Lwrite\@
    .irp j, 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16
    .if \j < {nargs_max}
    .quad .Lwrite\@
    .else
    .quad .Lover\@
    .endif
    .endr
    .if {nargs_max} > 17
    .rept {nargs_max} - 17
    .quad .Lwrite\@
    .endr
    .rept 256 - {nargs_max}
    .quad .Lover\@
    .endr
    .else
    .rept 256 - 17
    .quad .Lover\@
    .endr
    .endif
.Lslots2\@:
    .quad .Lslot\@_0
    .irp j, 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16
    .quad .Lslot\@_\j
    .endr
    .rept 256 - 17
    .quad .Lmany\@
    .endr
.popsection
.subsection 1
.Lnolev\@:
    cmp dword ptr [r15 + rdi*8 + 12], 0
    je .Llev\@
    jmp \slow
.Lover\@:
    # every count from NARGS_MAX on comes here, before stop, etop or the environment's record is written. The test is
    # the guard of the hand-over (and without it the fall into .Lmany would take r9, a count, for a slot pointer)
    cmp ecx, {nargs_max}
    jae \slow
.Lmany\@:
    mov edi, [r15 + rsi*8 + 12]
    mov esi, [r15 + rsi*8 + 8]
    cmp byte ptr [r15 + rdi*8 + {o_tag}], {bvar}
    je 2f
    or rdi, r8
1:  mov [r9 + rcx*8], rdi
    dec ecx
    cmp ecx, 16
    ja .Lmany\@
    jmp .Lslot\@_16
2:  mov edi, [r15 + rdi*8 + 8]
    neg rdi
    mov rdi, [r11 + rdi*8]
    jmp 1b
.subsection 0
.Lwrite\@:
    mov [r14 + {stop}], r11d
    add dword ptr [r14 + {stop} + 4], {eu}
    movabs rdi, {slots}
    mov [rdi + r10*8 + {envs}], r9d
    mov [rdi + r10*8 + {envs} + 4], ecx
    mov [rdi + r10*8 + {envs} + 8], r8
.if \have
    # The temporary environment is private to this comparison. Keep
    # the usual capacity, arity, head and level checks and reservations.
    # A variable result reads just one slot. Pass that argument with
    # the context to LKE_A_EQUAL, whose lookup follows any variable
    # (including a let value) just as filling that slot would do.
    cmp byte ptr [r15 + rax*8 + {o_tag}], {bvar}
    je .Lselect\@
.Lfillall\@:
.endif
    # r9 the slot before the first one, r11 the slot of the innermost variable, r8 the number of the context as an
    # environment, above
    mov r8, [r14 + {depth}]
    lea r9, [rdi + r9*8 - 8]
    lea r11, [rdi + r8*8 - 8]
    lea r8, [r8*{eu} + {eu}]
    shl r8, 32
    jmp qword ptr [.Lslots2\@ + rcx*8]
    .irp j, 16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1
.Lslot\@_\j:
    mov edi, [r15 + rsi*8 + 12]
    .if \j > 1
    mov esi, [r15 + rsi*8 + 8]
    .endif
    cmp byte ptr [r15 + rdi*8 + {o_tag}], {bvar}
    je .Lvarslot\@_\j
    or rdi, r8
.Lfilled\@_\j:
    mov [r9 + 8*\j], rdi
.subsection 1
.Lvarslot\@_\j:
    mov edi, [r15 + rdi*8 + 8]
    neg rdi
    mov rdi, [r11 + rdi*8]
    jmp .Lfilled\@_\j
.subsection 0
    .endr
.if \have
.subsection 1
.Lselect\@:
    mov r8d, [r15 + rax*8 + 8]
    cmp r8d, ecx
    jae .Lfillall\@
    test r8d, r8d
    jz 2f
1:  mov esi, [r15 + rsi*8 + 8]
    dec r8d
    jnz 1b
2:  mov eax, [r15 + rsi*8 + 12]
    mov r10d, [r14 + {depth}]
    lea r10d, [r10*{eu} + {eu}]
    jmp .Lslot\@_0
.subsection 0
.endif
.Lslot\@_0:
.endm
    # the closure (e\n, e\e) while it is a variable: what stands in the slot
.macro LKE_A_LOOK n e
    cmp byte ptr [r15 + r\n*8 + {o_tag}], {bvar}
    jne 2f
1:  movabs r8, {slots}
    mov ecx, [r8 + \e*8 + {envs}]
    add ecx, [r8 + \e*8 + {envs} + 4]
    sub ecx, [r15 + r\n*8 + 8]
    mov \e\()d, [r8 + rcx*8 - 4]
    mov e\n, [r8 + rcx*8 - 8]
    cmp byte ptr [r15 + r\n*8 + {o_tag}], {bvar}
    je 1b
2:
.endm
    # the types (esi, r10d) and (edx, r11d) are equal: `equal` in walk.rs. The stack lies at 16. \fall 1: \yes is the
    # next instruction, so the slow path falls into it
.macro LKE_A_EQUAL yes, fall=0
    LKE_A_LOOK si r10
    LKE_A_LOOK dx r11
    cmp esi, edx
    jne 1f
    cmp r10d, r11d
    je \yes
    test esi, esi
    jz 1f
    test dword ptr [r15 + rsi*8 + {o_range}], {open}
    jz \yes
1:  shl r10, 32
    shl r11, 32
    or rsi, r10
    or rdx, r11
    mov rdi, r14
    call {equal_c}
    test rax, rax
    .if \fall
    jnz .Lfail
    .else
    jz \yes
    jmp .Lfail
    .endif
.endm
    # rsi an application, walked, of the known type rax (left alone by the spine macro): that is the type at \want;
    # rdx the type wanted (left alone too), its environment in the frame
.macro LKE_A_FITS slow yes
    test dword ptr [r15 + rax*8 + {o_range}], {open}
    jz 7f
    LKE_A_SPINE \slow 1
    mov esi, eax
    mov r11d, [rsp + {f_want} + 4]
    LKE_A_EQUAL \yes, 1
.subsection 1
7:  xor r10d, r10d
    mov esi, eax
    mov r11d, [rsp + {f_want} + 4]
    LKE_A_EQUAL \yes, 0
.subsection 0
.endm
    # the same in .Lwith: the type wanted lies at [rsp] and [rsp + 4]
.macro LKE_A_FITS_W slow yes
    test dword ptr [r15 + rax*8 + {o_range}], {open}
    jz 7f
    LKE_A_SPINE \slow 1
    mov esi, eax
    mov edx, [rsp]
    mov r11d, [rsp + 4]
    LKE_A_EQUAL \yes
7:  xor r10d, r10d
    mov esi, eax
    mov edx, [rsp]
    mov r11d, [rsp + 4]
    LKE_A_EQUAL \yes
.endm
    # rsi an open application of known type: r9d the type its argument must have, r10d the environment of that. Any
    # trouble: .Lrare. rdx (the function) is left alone by the spine macro, so it is not read again
.macro LKE_A_WANT
    mov edx, [r15 + rsi*8 + 8]
    mov ecx, [r15 + rdx*8 + 16]
    mov r9d, [r15 + rcx*8 + 8]
    test dword ptr [r15 + r9*8 + {o_range}], {open}
    jz 7f
    mov r10d, [rsp]
    test r10d, r10d
    jnz 8f
    # the arguments of the function of the outermost open application, once: those of the others are among them
    mov rsi, [rbp - 8]
    mov esi, [r15 + rsi*8 + 8]
    LKE_A_SPINE .Lrare
    mov [rsp], r10d
    mov rcx, [r14 + {stop}]
    mov [rsp + {f_cur}], rcx
    mov ecx, [r15 + rdx*8 + 16]
    mov r9d, [r15 + rcx*8 + 8]
8:  # of them the first ones, as many as this function has. Its count is saturated too (NARGS_MAX: "that many or
    # more"), and the plain version counts it exactly (`nargs`), so a saturated count hands over
    movzx ecx, byte ptr [r15 + rdx*8 + {o_nargs}]
    cmp ecx, {nargs_max}
    jae .Lrare
    movabs r8, {slots}
    mov [r8 + r10*8 + {envs} + 4], ecx
.subsection 1
7:  xor r10d, r10d
    jmp 9f
.subsection 0
9:
.endm
    # the node rcx has the stamp edx now and had esi. The zero flag: it is to be walked
.macro LKE_A_MOVED f=LKE_A_CALL
    mov eax, edx
    mov edx, esi
    mov esi, ecx
    mov ecx, eax
    mov rdi, r14
    \f {moved_c}
    test al, al
.endm
    # the open node \n (a register), which has the stamp edx now, is to be walked: or is it a copy (`unlike` in alike.rs)?
    # Then \yes
.macro LKE_A_COPY n yes keep=0 f=LKE_A_CALL
.if {attack}
    push rcx
    push rdx
    mov edi, e\n
    LKE_A_CALL {least_c}
    test al, al
    pop rdx
    pop rcx
    jnz \yes
.endif
    cmp byte ptr [r15 + r\n*8 + {o_work}], {least}
    jb 9f
.if {attack}
    # least_c clobbers the caller-saved index.
    tzcnt r11, qword ptr [r15 + r\n*8]
.endif
    mov eax, [r13 + r11*4 + {doms}]
    movabs r8, {hash}
    mov esi, [r8 + r\n]
    imul edi, esi, {mix}
    crc32 edi, dword ptr [r8 + rax]
    and edi, {place}
    movabs r9, {met}
    cmp [r9 + rdi + {tags}], sil
    jne 78f
.if \keep
    push rcx
.endif
    mov rsi, [r9 + rdi*8]
    mov [r9 + rdi*8], e\n
    mov [r9 + rdi*8 + 4], edx
    mov eax, e\n
    mov ecx, edx
    mov edx, eax
    mov rdi, r14
    \f {known}
.if \keep
    pop rcx
.endif
    test al, al
    jnz \yes
    jmp 9f
78: mov [r9 + rdi + {tags}], sil
    mov [r9 + rdi*8], e\n
    mov [r9 + rdi*8 + 4], edx
9:
.endm
    # the same in .Lwith, where the type at hand and the depth are in registers: \yes reads them again. The first test
    # stands in front, so that the many small nodes cost it alone
.macro LKE_A_COPY_W n yes keep f
.if {attack} == 0
    cmp byte ptr [r15 + r\n*8 + {o_work}], {least}
    jb 8f
.endif
    mov [rsp], r9d
    mov [rsp + 4], r10d
    LKE_A_COPY \n \yes \keep \f
    mov r9d, [rsp]
    mov r10d, [rsp + 4]
    mov r8, [r14 + {depth}]
8:
.endm
    # the handlers of the words of a mode: argument k, this node, skip, cell, variable below binders, pattern with
    # levels. Mode 0: the next argument of the spine ecx; 1: what is left of it; 2: a binder's body; 3: its type.
    # `lodsd` takes the operand, and at the end the place of the next word's handler
.macro LKE_A_TH_WALK mode
.if \mode == 0
    mov edx, [r15 + rcx*8 + 12]
    mov ecx, [r15 + rcx*8 + 8]
.elseif \mode == 1
    mov edx, ecx
.elseif \mode == 2
    mov edx, [r15 + rcx*8 + 12]
.else
    mov edx, [r15 + rcx*8 + 8]
.endif
.endm
.macro LKE_A_TH_GO
    lodsd
    jmp rax
.endm
.macro LKE_A_TH_WORDS p, mode
\p\()_arg:
    LKE_A_TH_WALK \mode
    lodsd
    mov r9d, [{CELLS} + rax*4]
    cmp byte ptr [r15 + rdx*8 + {o_tag}], {bvar}
    jne 1f
    mov r11d, [r15 + rdx*8 + 8]
    # no test against BVS: a + e is below it (asserted below)
    cmp r9d, [r10d + r11d*4]
    jne .Lt_no
    LKE_A_TH_GO
1:  cmp word ptr [r15 + rdx*8 + {o_range}], 0
    jne 3f
    cmp r9d, edx
    jne .Lt_no
    LKE_A_TH_GO
3:  mov r11, rdx
    shl r11, 32
    or r11, r9
    # e + 8192 = (BV + 4 e + 32768 - BV) / 4
    lea edx, [r10 + 32768]
    sub edx, offset {BV}
    shr edx, 2
    cmp edx, 16384
    jae .Lt_no
    mov r9d, edx
    crc32 r9, r11
    and r9d, {mmask}
    shl r9d, 4
    cmp [{LIFM} + r9], r11
    jne 8f
    cmp [{LIFM} + r9 + 8], edx
    jne 8f
    LKE_A_TH_GO
8:  LKE_A_SAVE
    lea rdi, [{LIFM} + r9]
    lea ecx, [rdx - 8192]
    mov esi, r11d
    mov rdx, r11
    shr rdx, 32
    xor r8d, r8d
    LKE_A_CALL {lift_c}
    LKE_A_BACK
    jz .Lt_no
    LKE_A_TH_GO
\p\()_node:
    lodsd
.if \mode == 1
    cmp eax, ecx
.elseif \mode == 3
    cmp eax, [r15 + rcx*8 + 8]
.else
    cmp eax, [r15 + rcx*8 + 12]
.endif
    jne .Lt_no
.if \mode == 0
    mov ecx, [r15 + rcx*8 + 8]
.endif
    LKE_A_TH_GO
\p\()_skip:
.if \mode == 0
    mov ecx, [r15 + rcx*8 + 8]
.endif
    add rsi, 4
    LKE_A_TH_GO
\p\()_cell:
    LKE_A_TH_WALK \mode
    lodsd
    mov [{CELLS} + rax*4], edx
    LKE_A_TH_GO
\p\()_var:
    LKE_A_TH_WALK \mode
    lodsd
    LKE_A_SAVE
    mov ecx, eax
    shr ecx, 6
    and eax, 63
    mov edi, [{CELLS} + rax*4]
    mov esi, edx
    mov edx, r10d
    sub edx, offset {BV}
    shr edx, 2
    LKE_A_CALL {under_c}
    LKE_A_BACK
    jz .Lt_no
    LKE_A_TH_GO
\p\()_lev:
    LKE_A_TH_WALK \mode
    lodsd
    LKE_A_SAVE
    mov esi, eax
    mov ecx, edx
    mov rdx, r8
    shr rdx, 32
    mov rdi, r14
    LKE_A_CALL {closed_c}
    LKE_A_BACK
    jz .Lt_no
    LKE_A_TH_GO
.endm

    # The loop of a visit, twice: \s the suffix, \first 1 for the text without a frame, 0 for the text with one.
    # A visit that leaves no argument open never makes a frame: it pays neither `push rbp; mov rbp, rsp` at the entry
    # nor `cmp rsp, rbp; jne .Largs; pop rbp` at .Ldone, only a bare `ret`. At the first open argument the first text
    # makes the frame (`push rbp; mov rbp, rsp; push rbx`) and goes on in the second, which is the old loop; there
    # rsp < rbp always, so .Ldone falls into .Largs. rbp is the frame of the second text or, where no frame was made,
    # the caller's; the root frame of lke_app and lke_under ends the chain of .Lfail.
.macro LKE_A_LOOP s, first
.Lstep\s:
    mov ecx, [r15 + rbx*8 + 12]
    # the stamp first: one argument in twenty is clean, and a clean node that has this stamp was walked here all the
    # same. The word of a constant is no stamp (2 above): it is closed, and .Lclosed looks at the tag before the word
    LKE_A_STAMP rcx .Lclosed\s .Lnext\s
    mov eax, [r15 + rcx*8 + {o_tag}]
    test ah, {f_clean}
    jnz .Lnext\s
    cmp al, {app}
    jb .Lsee\s
    LKE_A_MARK rcx
    ja .Lnoapp\s
    test esi, esi
    jnz .Lmoved\s
.Lfresh\s:
    LKE_A_COPY cx .Lnext\s 1
.Lnew\s:
    push rbx
    mov ebx, ecx
    call .Lvisit
    pop rbx
.Lnext\s:
    mov ebx, [r15 + rbx*8 + 8]
    # only an application has F_ARG. A clean one is gone down like any other: all below it is clean, nothing is stamped
    test byte ptr [r15 + rbx*8 + {o_flags}], {f_arg}
    jnz .Lstep\s
    mov eax, [r15 + rbx*8 + {o_tag}]
    test ah, {f_clean}
    jnz .Ldone\s
    cmp al, {app}
    jne .Lhead\s
    LKE_A_STAMP rbx .Lfclosed\s .Ldone\s
    LKE_A_MARK rbx
    test esi, esi
    jnz .Lfmoved\s
.Lffresh\s:
    LKE_A_COPY bx .Ldone\s
    # it is not settled: a variable is asked about here
.Lowes\s:
    mov ecx, [r15 + rbx*8 + 12]
    cmp byte ptr [r15 + rcx*8 + {o_tag}], {bvar}
    jne .Lpush\s
    cmp dword ptr [r15 + rbx*8 + 16], 0
    je .Lpush\s
    # variable i: rsi becomes i + 1, r8d the type written at its cell
    mov esi, [r15 + rcx*8 + 8]
    mov r8d, [r13 + rsi*4 + {doms}]
    inc esi
    test r8d, r8d
    js .Lpush\s
    mov edi, [r15 + rbx*8 + 8]
    mov eax, [r15 + rdi*8 + 16]
    mov r9d, [r15 + rax*8 + 8]
    LKE_A_ONE .Lnext\s .Lagain\s .Lwhole\s
.Lwhole\s:
    mov rdi, r14
    mov esi, ebx
    LKE_A_CALL {var_c}
    test al, al
    jnz .Lnext\s
    jmp .Lpush\s
.Lagain\s:
    mov rdi, r14
    mov esi, ebx
    LKE_A_CALL {again_c}
    test al, al
    jnz .Lnext\s
.Lpush\s:
    cmp rsp, [{SP_MIN}]
    jb .Ldeep
    .if \first
    # the first open argument: the frame is made here, and the rest of the visit runs in the second text
    push rbp
    mov rbp, rsp
    push rbx
    jmp .Lnext_v1
    .else
    push rbx
    jmp .Lnext\s
    .endif
.Lfmoved\s:
    mov ecx, ebx
    LKE_A_MOVED
    jnz .Ldone\s
    mov edx, [r12 + rbx]
    tzcnt r11, qword ptr [r15 + rbx*8]
    jmp .Lffresh\s
.Lhead\s:
    mov rdi, r14
    mov esi, ebx
    LKE_A_CALL {see_c}
    test rax, rax
    jz .Ldone\s
    jmp .Lfail
.Lfclosed\s:
    cmp dword ptr [r12 + rbx], -1
    je .Ldone\s
    LKE_A_KEEP rbx
    mov dword ptr [r12 + rbx], -1
    jmp .Lowes\s
.Lclosed\s:
    mov eax, [r15 + rcx*8 + {o_tag}]
    test ah, {f_clean}
    jnz .Lnext\s
    cmp al, {app}
    jb .Lsee\s
    cmp dword ptr [r12 + rcx], -1
    je .Lnext\s
    LKE_A_KEEP rcx
    mov dword ptr [r12 + rcx], -1
    cmp al, {app}
    je .Lnew\s
    jmp .Lenter\s
.Lsee\s:
    mov rdi, r14
    mov esi, ecx
    LKE_A_CALL {see_c}
    test rax, rax
    jz .Lnext\s
    jmp .Lfail
.Lnoapp\s:
    test esi, esi
    jz 1f
    push rcx
    LKE_A_MOVED
    pop rcx
    jnz .Lnext\s
    mov edx, [r12 + rcx]
    tzcnt r11, qword ptr [r15 + rcx*8]
1:  LKE_A_COPY cx .Lnext\s 1
.Lenter\s:
    mov rdi, r14
    mov esi, ecx
    LKE_A_CALL {enter_c}
    test rax, rax
    jz .Lnext\s
    jmp .Lfail
.Lmoved\s:
    push rcx
    LKE_A_MOVED
    pop rcx
    jnz .Lnext\s
    mov edx, [r12 + rcx]
    tzcnt r11, qword ptr [r15 + rcx*8]
    jmp .Lfresh\s
.Ldone\s:
    .if \first
    ret
    .endif
.endm

    .pushsection .text.lke_app, "ax", @progbits
    # the parts out of line, behind everything else, have a name of their own in a profile
.subsection 1
    .type lke_app_far, @function
lke_app_far:
.subsection 0
    .globl lke_app
    .type lke_app, @function
    .p2align 6
lke_app:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r14, rdi
    mov r13, rdx
    movabs r15, {nodes}
    movabs r12, {stamps}
    mov ebx, esi
    # the root frame: [rbp] = 0 ends the chain of .Lfail; a visit that makes no frame leaves rbp here
    xor ebp, ebp
    push rbp
    mov rbp, rsp
    call .Lvisit
    xor eax, eax
    pop rbp
.Lout:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
    .p2align 4
.Lvisit:
    cmp rsp, [{SP_MIN}]
    jb .Ldeep
    test byte ptr [r15 + rbx*8 + {o_flags}], {f_arg}
    jz .Lowes_v0
    LKE_A_LOOP _v0, 1
    LKE_A_LOOP _v1, 0
    # The arguments that are open, the innermost first (`argument_at` in walk.rs): rbx the place in the list, below the
    # list what they share
.Largs:
    mov rbx, rsp
    sub rsp, {frame}
    and rsp, -16
    mov rax, [r14 + {stop}]
    mov qword ptr [rsp], 0
    mov [rsp + {f_mark}], rax
    mov [rsp + {f_cur}], rax
.Larg:
    mov rsi, [rbx]
    mov ecx, [r15 + rsi*8 + 12]
    mov eax, [r15 + rcx*8 + {o_tag}]
    cmp al, {app}
    jne .Lother
    test ah, {f_clean}
    jnz .Lseen
    LKE_A_STAMP rcx .Laclosed .Lseen
    LKE_A_MARK rcx
    test esi, esi
    jnz .Lamoved
.Lafresh:
    LKE_A_COPY cx .Lseen 1
.Lavisit:
    push rbx
    mov ebx, ecx
    call .Lvisit
    pop rbx
.Lseen:
    mov rsi, [rbx]
    cmp dword ptr [r15 + rsi*8 + 16], 0
    je .Lrare
    mov edi, [r15 + rsi*8 + 12]
    mov eax, [r15 + rdi*8 + 16]
    test eax, eax
    jz .Lrare
    # rax the type it has: the spine macros leave it alone
    LKE_A_WANT
    # rdx the type wanted: the spine macro of the type it has leaves it alone; its environment is in the frame
    mov edx, r9d
    mov [rsp + {f_want} + 4], r10d
    # the type it has
    mov rsi, [rbx]
    mov esi, [r15 + rsi*8 + 12]
    LKE_A_FITS .Lrare .Lfits
.Lfits:
    mov rax, [rsp + {f_cur}]
    mov [r14 + {stop}], rax
.Lanext:
    add rbx, 8
    cmp rbx, rbp
    jne .Larg
    mov rax, [rsp + {f_mark}]
    mov [r14 + {stop}], rax
    leave
    ret
.Lunder:
    LKE_A_WANT
    push rbx
    mov rcx, [rbx]
    mov ecx, [r15 + rcx*8 + 12]
    call .Lwith
    pop rbx
    jmp .Lanext
    # a variable, whose type is written at its cell and is read in the cells below it (`type_of_var`)
.Lavar:
    LKE_A_WANT
    mov edx, r9d
    mov r11d, r10d
    mov rcx, [rbx]
    mov ecx, [r15 + rcx*8 + 12]
    mov ecx, [r15 + rcx*8 + 8]
    mov eax, [r14 + {depth}]
    sub eax, ecx
    mov esi, [r13 + rcx*4 + {doms}]
    xor r10d, r10d
    test dword ptr [r15 + rsi*8 + {o_range}], {open}
    jz 1f
    lea r10d, [rax*{eu}]
1:  LKE_A_EQUAL .Lfits
.Lother:
    # a lambda or a `let` is walked with the type it must have, a variable has one; the rest is rare
    cmp dword ptr [r15 + rsi*8 + 16], 0
    je .Lrare
    cmp al, {lam}
    je .Lunder
    cmp al, {bvar}
    je .Lavar
    cmp al, {let_}
    je .Lunder
.Lrare:
    mov rcx, rsp
    mov rdx, [rbx]
    mov rsi, [rbp - 8]
    mov rdi, r14
    call {argument_c}
    test rax, rax
    jnz .Lfail
    mov rax, [r14 + {stop}]
    mov [rsp + {f_cur}], rax
    jmp .Lanext
.Laclosed:
    cmp dword ptr [r12 + rcx], -1
    je .Lseen
    LKE_A_KEEP rcx
    mov dword ptr [r12 + rcx], -1
    jmp .Lavisit
.Lamoved:
    LKE_A_MOVED call
    jnz .Lseen
    mov rcx, [rbx]
    mov ecx, [r15 + rcx*8 + 12]
    mov edx, [r12 + rcx]
    tzcnt r11, qword ptr [r15 + rcx*8]
    jmp .Lafresh

    # The lambda or `let` rcx has the type (r9d, r10d) (`has_type_under` in walk.rs). The frame: [rbp - 8] the place of
    # the innermost cell before; [rsp] the type at hand when a call needs it, [rsp + 8] what is free before (stop and
    # etop; [rsp + 12] the etop at the start), [rsp + 16] the depth before, [rsp + 24] the type of the body. rbx the
    # term at hand; r9d, r10d the type at hand; r8 the depth, always also in [r14 + depth] (the calls read it there).
    # The type at hand, the depth, the binder's type node and the slots' address stay in registers where no call is
    # made; they are saved to [rsp] and reloaded only around a call.
.Lwith:
    push rbp
    mov rbp, rsp
    push r13
    sub rsp, 32
    and rsp, -16
    cmp rsp, [{SP_MIN}]
    jb .Ldeep
    mov rax, [r14 + {stop}]
    mov r8, [r14 + {depth}]
    mov [rsp + 8], rax
    mov [rsp + 16], r8
    mov ebx, ecx
.Lunext:
    LKE_A_NEXT
.Lupi:
    LKE_A_STAMP rbx .Luclosed .Luseen_ld
    LKE_A_MARK rbx
    test esi, esi
    jnz .Lumoved
.Lufresh:
    LKE_A_COPY_W bx .Luseen_re 0 call
    # the binder's type is new here: it is walked, and is a type
.Lunew:
    mov ecx, [r15 + rbx*8 + 8]
    mov eax, [r15 + rcx*8 + {o_tag}]
    test ah, {f_clean}
    jnz .Lutype
    cmp al, {sort}
    jbe .Lutype
    cmp al, {app}
    jne .Lusee
    LKE_A_STAMP rcx .Ludclosed .Lutype
    LKE_A_MARK rcx
    test esi, esi
    jnz .Ludmoved
.Ludfresh:
    LKE_A_COPY_W cx .Lutype_re 1 LKE_A_CALL
.Luvisit:
    mov [rsp], r9d
    mov [rsp + 4], r10d
    push rbx
    mov ebx, ecx
    call .Lvisit
    pop rbx
    mov r9d, [rsp]
    mov r10d, [rsp + 4]
    mov ecx, [r15 + rbx*8 + 8]
    mov r8, [r14 + {depth}]
    # it is a type. No file can show that this is asked: the comparison with the wanted domain, the domain of a well
    # typed function type, comes right after
.Lutype:
    mov esi, ecx
    movzx eax, byte ptr [r15 + rsi*8 + {o_tag}]
    cmp eax, {sort}
    je .Luseen
    lea edx, [rax - {const_}]
    cmp edx, {app} - {const_}
    ja .Luistype
    mov edx, [r15 + rsi*8 + 16]
    cmp byte ptr [r15 + rdx*8 + {o_tag}], {sort}
    jne .Luistype
    # it is the domain wanted
.Luseen:
    mov edx, [r15 + r9*8 + 8]
    lea r11d, [r8*{eu} + {eu}]
    cmp byte ptr [r15 + rsi*8 + {o_tag}], {bvar}
    jne .Luseq_nb
    # the binder's type is a variable: looked up in esi; the original node is reloaded at .Luequal_b
1:  movabs rax, {slots}
    mov ecx, [rax + r11*8 + {envs}]
    add ecx, [rax + r11*8 + {envs} + 4]
    sub ecx, [r15 + rsi*8 + 8]
    mov r11d, [rax + rcx*8 - 4]
    mov esi, [rax + rcx*8 - 8]
    cmp byte ptr [r15 + rsi*8 + {o_tag}], {bvar}
    je 1b
    cmp byte ptr [r15 + rdx*8 + {o_tag}], {bvar}
    jne 3f
    mov edi, r10d
2:  movabs rax, {slots}
    mov ecx, [rax + rdi*8 + {envs}]
    add ecx, [rax + rdi*8 + {envs} + 4]
    sub ecx, [r15 + rdx*8 + 8]
    mov edi, [rax + rcx*8 - 4]
    mov edx, [rax + rcx*8 - 8]
    cmp byte ptr [r15 + rdx*8 + {o_tag}], {bvar}
    je 2b
    cmp esi, edx
    jne .Luseq
    cmp r11d, edi
    je .Luequal_b
    test esi, esi
    jz .Luseq
    test dword ptr [r15 + rsi*8 + {o_range}], {open}
    jz .Luequal_b
    jmp .Luseq
3:  cmp esi, edx
    jne .Luseq_b
    cmp r11d, r10d
    je .Luequal_b
    test esi, esi
    jz .Luseq_b
    test dword ptr [r15 + rsi*8 + {o_range}], {open}
    jz .Luequal_b
    jmp .Luseq_b
.Luseq_nb:
    cmp byte ptr [r15 + rdx*8 + {o_tag}], {bvar}
    jne 5f
    mov edi, r10d
4:  movabs rax, {slots}
    mov ecx, [rax + rdi*8 + {envs}]
    add ecx, [rax + rdi*8 + {envs} + 4]
    sub ecx, [r15 + rdx*8 + 8]
    mov edi, [rax + rcx*8 - 4]
    mov edx, [rax + rcx*8 - 8]
    cmp byte ptr [r15 + rdx*8 + {o_tag}], {bvar}
    je 4b
    cmp esi, edx
    jne .Luseq
    cmp r11d, edi
    je .Luequal
    test esi, esi
    jz .Luseq
    test dword ptr [r15 + rsi*8 + {o_range}], {open}
    jz .Luequal
    jmp .Luseq
5:  cmp esi, edx
    jne .Luseq_b
    cmp r11d, r10d
    je .Luequal
    test esi, esi
    jz .Luseq_b
    test dword ptr [r15 + rsi*8 + {o_range}], {open}
    jz .Luequal
.Luseq_b:
    mov edi, r10d
.Luseq:
    shl r11, 32
    shl rdi, 32
    or rsi, r11
    or rdx, rdi
    mov [rsp], r9d
    mov [rsp + 4], r10d
    mov rdi, r14
    call {equal_c}
    mov r9d, [rsp]
    mov r10d, [rsp + 4]
    mov esi, [r15 + rbx*8 + 8]
    mov r8, [r14 + {depth}]
    test rax, rax
    jz .Luequal
    jmp .Lfail
.Luequal_b:
    mov esi, [r15 + rbx*8 + 8]
.Luequal:
    # its variable
    cmp r8, {deepest}
    jae .Lupush
    xor edx, edx
    test r8, r8
    cmovne edx, [r13]
    movabs r11, {kids}
    mov ecx, [r11 + rdx*4]
    test ecx, ecx
    jz .Lupush_miss
    mov rdi, rcx
    shl rdi, 4
    movabs r11, {slots}
    # the same type, and no value
    cmp [r11 + rdi + {cells}], rsi
    jne .Lupush_miss
    # in the chain, and in the chain the other way round with its type
    mov [r11 + r8*4 + {chain}], ecx
    mov [r13 - 4], ecx
    mov [r13 + {doms} - 4], esi
    mov dword ptr [r11 + r8*8], 0
    mov [r11 + r8*8 + 4], r8d
    inc r8
    mov [r14 + {depth}], r8
.Lupushed:
    sub r13, 4
.Lupushed_after:
    # r8 the depth now. The body, and the type it must have: the body of the function type
    mov r9d, [r15 + r9*8 + 12]
    lea edx, [r8*{eu}]
    cmp r10d, edx
    jne .Luextend
    add r10d, {eu}
    mov ebx, [r15 + rbx*8 + 12]
    jmp .Lunext
    # the binder's cell is not the last one pushed over `next` (or none): intern it and push it here. `KIDS` was
    # looked in above and missed, and the depth is below `deepest`, so `push` would do nothing else.
.Lupush_miss:
    mov [rsp], r9d
    mov [rsp + 4], r10d
    mov rdi, r14
    call {intern_c}
    mov r9d, [rsp]
    mov r10d, [rsp + 4]
    mov r8, [r14 + {depth}]
    movabs r11, {slots}
    mov esi, [r15 + rbx*8 + 8]
    mov [r11 + r8*4 + {chain}], eax
    mov [r13 - 4], eax
    mov [r13 + {doms} - 4], esi
    mov dword ptr [r11 + r8*8], 0
    mov [r11 + r8*8 + 4], r8d
    inc r8
    mov [r14 + {depth}], r8
    sub r13, 4
    jmp .Lupushed_after
    # The environment t.e with the new variable (`extend`), whose slot is the context's last one. An environment this
    # frame made (its number is at or above the etop at the frame's start, [rsp + 12]) is nobody else's: condition 11
    # gives environment numbers out from etop, which inside a frame only goes up, and the frame puts etop back at its
    # end. So if its slots are the last ones it is extended in place: the slot goes behind them and its record's
    # length is counted up; no new environment number is made. The plain version does the same (`under_own`).
.Luextend:
    movabs r11, {slots}
    cmp r10d, [rsp + 12]
    jb .Luextend_new
    mov ecx, [r14 + {stop}]
    cmp ecx, {slots_end}
    jae .Luslow
    mov esi, [r11 + r10*8 + {envs}]
    add esi, [r11 + r10*8 + {envs} + 4]
    cmp esi, ecx
    jne .Luextend_new
    mov rax, [r11 + r8*8 - 8]
    mov [r11 + rcx*8], rax
    inc dword ptr [r14 + {stop}]
    inc dword ptr [r11 + r10*8 + {envs} + 4]
    mov ebx, [r15 + rbx*8 + 12]
    jmp .Lunext
.Luextend_new:
    mov esi, [r11 + r10*8 + {envs}]
    mov edx, [r11 + r10*8 + {envs} + 4]
    mov ecx, [r14 + {stop}]
    mov edi, [r14 + {stop} + 4]
    lea eax, [rcx + rdx + 1]
    cmp eax, {slots_end}
    ja .Luslow
    cmp edi, {envs_end}
    jae .Luslow
    lea eax, [rsi + rdx]
    cmp eax, ecx
    jne .Lucopy
    # the environment rdi: from esi, edx slots and one more, which is ecx
.Luappend:
    mov rax, [r11 + r8*8 - 8]
    mov [r11 + rcx*8], rax
    mov rax, [r11 + r10*8 + {envs} + 8]
    inc ecx
    inc edx
    mov [r14 + {stop}], ecx
    add dword ptr [r14 + {stop} + 4], {eu}
    mov [r11 + rdi*8 + {envs}], esi
    mov [r11 + rdi*8 + {envs} + 4], edx
    mov [r11 + rdi*8 + {envs} + 8], rax
    mov r10d, edi
    mov ebx, [r15 + rbx*8 + 12]
    jmp .Lunext
    # its slots are not the last ones: they are copied, four at a time (behind `slots_end` there is room for that)
.Lucopy:
    push rdi
    lea rsi, [r11 + rsi*8]
    lea rax, [r11 + rcx*8]
    xor edi, edi
1:  vmovdqu ymm0, [rsi + rdi*8]
    vmovdqu [rax + rdi*8], ymm0
    add edi, 4
    cmp edi, edx
    jb 1b
    pop rdi
    mov esi, ecx
    add ecx, edx
    jmp .Luappend
    # the body
.Lubody:
    cmp al, {let_}
    je .Lulet
    cmp al, {app}
    jne .Lufits
    test ah, {f_clean}
    jnz .Lubseen
    LKE_A_STAMP rbx .Lubclosed .Lubseen
    LKE_A_MARK rbx
    test esi, esi
    jnz .Lubmoved
    mov [rsp], r9d
    mov [rsp + 4], r10d
.Lubfresh:
    LKE_A_COPY bx .Lubseen_s 0 call
.Lubvisit:
    push rbx
    call .Lvisit
    pop rbx
    jmp .Lubseen_s
.Lubseen:
    mov [rsp], r9d
    mov [rsp + 4], r10d
.Lubseen_s:
    mov eax, [r15 + rbx*8 + 16]
    test eax, eax
    jz .Lufitsc
    mov esi, ebx
    LKE_A_FITS_W .Lufitsc .Ludone
.Ludone:
    mov rax, [rsp + 8]
    mov rdx, [rsp + 16]
    mov r13, [rbp - 8]
    mov [r14 + {stop}], rax
    mov [r14 + {depth}], rdx
    leave
    ret
.Lufits:
    mov [rsp], r9d
    mov [rsp + 4], r10d
    mov rdi, r14
    mov esi, ebx
    call {see_c}
    test rax, rax
    jnz .Lfail
.Lufitsc:
    mov esi, ebx
    mov rdx, [rsp]
    mov rdi, r14
    call {fits_c}
    test rax, rax
    jz .Ludone
    jmp .Lfail
.Lulet:
    mov [rsp], r9d
    mov [rsp + 4], r10d
    mov rdi, r14
    mov esi, ebx
    call {let_c}
    test rax, rax
    jnz .Lfail
    sub r13, 4
    mov r9d, [rsp]
    mov r10d, [rsp + 4]
    mov r8, [r14 + {depth}]
    mov ebx, [r15 + rbx*8 + 16]
    jmp .Lunext
.Lutopi:
    mov [rsp], r9d
    mov [rsp + 4], r10d
    mov rsi, rsp
    mov rdi, r14
    call {to_pi_c}
    test rax, rax
    jnz .Lfail
    mov r9d, [rsp]
    mov r10d, [rsp + 4]
    mov r8, [r14 + {depth}]
    jmp .Lupi
.Lutype_re:
    mov r9d, [rsp]
    mov r10d, [rsp + 4]
    mov r8, [r14 + {depth}]
    mov ecx, [r15 + rbx*8 + 8]
    jmp .Lutype
.Luseen_re:
    mov r9d, [rsp]
    mov r10d, [rsp + 4]
    mov r8, [r14 + {depth}]
.Luseen_ld:
    mov esi, [r15 + rbx*8 + 8]
    jmp .Luseen
.Luclosed:
    cmp dword ptr [r12 + rbx], -1
    je .Luseen_ld
    LKE_A_KEEP rbx
    mov dword ptr [r12 + rbx], -1
    jmp .Lunew
.Lumoved:
    mov [rsp], r9d
    mov [rsp + 4], r10d
    mov ecx, ebx
    LKE_A_MOVED call
    mov r9d, [rsp]
    mov r10d, [rsp + 4]
    mov r8, [r14 + {depth}]
    jnz .Luseen_ld
    mov edx, [r12 + rbx]
    tzcnt r11, qword ptr [r15 + rbx*8]
    jmp .Lufresh
.Ludclosed:
    cmp dword ptr [r12 + rcx], -1
    je .Lutype
    LKE_A_KEEP rcx
    mov dword ptr [r12 + rcx], -1
    jmp .Luvisit
.Ludmoved:
    mov [rsp], r9d
    mov [rsp + 4], r10d
    LKE_A_MOVED call
    mov r9d, [rsp]
    mov r10d, [rsp + 4]
    mov r8, [r14 + {depth}]
    mov ecx, [r15 + rbx*8 + 8]
    jnz .Lutype
    mov edx, [r12 + rcx]
    tzcnt r11, qword ptr [r15 + rcx*8]
    jmp .Ludfresh
.Lubclosed:
    cmp dword ptr [r12 + rbx], -1
    je .Lubseen
    LKE_A_KEEP rbx
    mov dword ptr [r12 + rbx], -1
    mov [rsp], r9d
    mov [rsp + 4], r10d
    jmp .Lubvisit
.Lubmoved:
    mov [rsp], r9d
    mov [rsp + 4], r10d
    mov ecx, ebx
    LKE_A_MOVED call
    jnz .Lubseen_s
    mov edx, [r12 + rbx]
    tzcnt r11, qword ptr [r15 + rbx*8]
    jmp .Lubfresh
.Lusee:
    mov [rsp], r9d
    mov [rsp + 4], r10d
    mov rdi, r14
    mov esi, ecx
    call {see_c}
    mov r9d, [rsp]
    mov r10d, [rsp + 4]
    mov r8, [r14 + {depth}]
    mov ecx, [r15 + rbx*8 + 8]
    test rax, rax
    jz .Lutype
    jmp .Lfail
.Luistype:
    cmp eax, {pi}
    je .Luseen
    mov [rsp], r9d
    mov [rsp + 4], r10d
    mov rdi, r14
    call {is_type_c}
    mov r9d, [rsp]
    mov r10d, [rsp + 4]
    mov r8, [r14 + {depth}]
    mov esi, [r15 + rbx*8 + 8]
    test rax, rax
    jz .Luseen
    jmp .Lfail
.Lupush:
    mov [rsp], r9d
    mov [rsp + 4], r10d
    mov rdi, r14
    call {push_c}
    mov r9d, [rsp]
    mov r10d, [rsp + 4]
    mov r8, [r14 + {depth}]
    jmp .Lupushed
.Luslow:
    mov [rsp], r9d
    mov [rsp + 4], r10d
    mov edx, [rsp + 12]
    mov esi, r10d
    mov rdi, r14
    call {extend_c}
    mov r9d, [rsp]
    mov r10d, eax
    mov r8, [r14 + {depth}]
    mov ebx, [r15 + rbx*8 + 12]
    jmp .Lunext

.Ldeep:
    LKE_A_CALL {deep_c}
.Lfail:
    # rax the failure: back to the first frame
    mov rcx, [rbp]
    test rcx, rcx
    jz 1f
    mov rbp, rcx
    jmp .Lfail
1:  mov rsp, rbp
    pop rbp
    jmp .Lout
    # The threaded programs: a word is the place of its handler and its operand, and each handler ends with a jump to the
    # next one. rsi the program behind the handler's place, r15 nodes, r12 stamps, r13 the cell, r14 the kernel, r8 the
    # head's levels above, r10d BV + 4 e, e by how much variables move, ecx the node of the spine at hand, rdi where yes
    # and no lie; rbx, rbp, rsp stay
    .p2align 4
.Lt_full:
    movzx ecx, word ptr [rsi]
    mov ecx, [{CELLS} + rcx*4]
    mov r9d, [r15 + rcx*8 + {o_tag}]
    and r9d, {sig}
    cmp r9d, [rsi + 4]
    jne .Lt_no
    mov edx, [r15 + rcx*8 + {o_head}]
    mov r9d, [r15 + rdx*8 + 8]
    cmp r9d, [rsi + 8]
    jne .Lt_no
    cmp byte ptr [r15 + rdx*8 + {o_tag}], {const_}
    jne .Lt_no
    mov r9d, [rsi + 12]
    mov edx, [r15 + rdx*8 + 12]
    # the same list without parameters
    cmp r9d, edx
    je 1f
    lea r11, [r8 + r9]
    LKE_A_LEV 1f, .Lt_no
1:  add rsi, 16
    LKE_A_TH_GO
    # what is left of a spine, and a binder: tag and number of arguments
.Lt_rest:
.Lt_bind:
    movzx ecx, word ptr [rsi]
    mov ecx, [{CELLS} + rcx*4]
    mov r9d, [r15 + rcx*8 + {o_tag}]
    and r9d, {sig}
    cmp r9d, [rsi + 4]
    jne .Lt_no
    add rsi, 16
    LKE_A_TH_GO
.Lt_varseg:
    movzx ecx, word ptr [rsi]
    mov ecx, [{CELLS} + rcx*4]
    movzx r9d, byte ptr [r15 + rcx*8 + {o_nargs}]
    cmp r9b, [rsi + 2]
    jb .Lt_no
    add rsi, 16
    LKE_A_TH_GO
.Lt_yes:
    jmp qword ptr [rdi]
.Lt_no:
    jmp qword ptr [rdi + 8]
    LKE_A_TH_WORDS .Lt_s, 0
    LKE_A_TH_WORDS .Lt_r, 1
    LKE_A_TH_WORDS .Lt_b1, 2
    LKE_A_TH_WORDS .Lt_b2, 3
    .size lke_app, . - lke_app

    .globl lke_under
    .type lke_under, @function
    .p2align 4
lke_under:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r14, rdi
    mov r13, rdx
    movabs r15, {nodes}
    movabs r12, {stamps}
    mov r9d, ecx
    mov r10, rcx
    shr r10, 32
    mov ecx, esi
    # the root frame, as in lke_app
    xor ebp, ebp
    push rbp
    mov rbp, rsp
    call .Lwith
    xor eax, eax
    pop rbp
    jmp .Lout
    .size lke_under, . - lke_under

    .globl lke_one
    .type lke_one, @function
    .p2align 4
lke_one:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r14, rdi
    movabs r15, {nodes}
    movabs r12, {stamps}
    mov edi, esi
    mov r9d, edx
    mov esi, r8d
    mov r8d, ecx
    LKE_A_ONE .Lone1 .Lone0 .Lone2
.Lone1:
    mov eax, 1
    jmp .Lout
.Lone0:
    xor eax, eax
    jmp .Lout
.Lone2:
    mov eax, 2
    jmp .Lout
    .size lke_one, . - lke_one
.subsection 1
    .size lke_app_far, . - lke_app_far
.subsection 0
    .pushsection .rodata.lke_app, "a", @progbits
    .balign 8
    .globl lke_a_th
lke_a_th:
    .long .Lt_full
    .long .Lt_rest
    .long .Lt_varseg
    .long .Lt_bind
    .long .Lt_yes
    .long .Lt_s_arg
    .long .Lt_s_node
    .long .Lt_s_skip
    .long .Lt_s_cell
    .long .Lt_s_var
    .long .Lt_s_lev
    .long .Lt_r_arg
    .long .Lt_r_node
    .long .Lt_r_skip
    .long .Lt_r_cell
    .long .Lt_r_var
    .long .Lt_r_lev
    .long .Lt_b1_arg
    .long .Lt_b1_node
    .long .Lt_b1_skip
    .long .Lt_b1_cell
    .long .Lt_b1_var
    .long .Lt_b1_lev
    .long .Lt_b2_arg
    .long .Lt_b2_node
    .long .Lt_b2_skip
    .long .Lt_b2_cell
    .long .Lt_b2_var
    .long .Lt_b2_lev
    .popsection
    .popsection
"#,
    both = const cfg!(audit) as u32,
    nodes = const BASE, stamps = const STAMPS_AT, cells = const CELLS_AT - SLOTS_AT, doms = const DOMS_AT - DOWN_AT, chain = const CHAIN_AT - SLOTS_AT, SP_MIN = sym SP_MIN,
    PROG = sym PROG, OC = sym OC, LIFM = sym LIFM, ENVM = sym ENVM, LEVM = sym LEVM, CELLS = sym CELLS, BV = sym BV,
    domains = const DOMAINS as i32, pshift = const 32 - PB,
    pmask = const (1u32 << PB) - 1, mmask = const (1u32 << MB) - 1, lmask = const (1u32 << LB) - 1,
    top = const TOP, sig = const SIG,
    HEADS = sym HEADS, nargs_max = const NARGS_MAX, eu = const EU,
    stop = const offset_of!(Kernel, cl) + offset_of!(Clos, stop),
    depth = const offset_of!(Kernel, cl) + offset_of!(Clos, chain), deepest = const DEPTH - 1,
    slots_end = const SLOTS_MAX - DEPTH, envs_end = const ENVS_MAX * EU as usize,
    envs = const ENVS_AT - SLOTS_AT, slots = const SLOTS_AT, kids = const KIDS_AT,
    open = const 0xffff | (F_LP as u32) << 24,
    frame = const FRAME, f_mark = const F_MARK, f_cur = const F_CUR, f_want = const F_WANT,
    argument_c = sym argument_c, equal_c = sym equal_c, fits_c = sym fits_c, to_pi_c = sym to_pi_c,
    is_type_c = sym is_type_c, push_c = sym push_c, intern_c = sym intern_c, extend_c = sym extend_c, let_c = sym let_c,
    enter_c = sym enter_c, see_c = sym see_c, deep_c = sym deep_c, moved_c = sym moved_c,
    known = sym crate::alike::known, least_c = sym least_c, attack = const cfg!(alike_attack) as u32, o_work = const offset_of!(Rec, work), least = const crate::alike::LEAST,
    hash = const crate::alike::HASH_AT, met = const crate::alike::MET_AT, mix = const crate::alike::MIX as i32,
    place = const crate::alike::PLACE, tags = const crate::alike::TAGS as i32,
    var_c = sym var_c, again_c = sym again_c, env_c = sym env_c, closed_c = sym closed_c, lift_c = sym lift_c,
    under_c = sym under_c,
    o_range = const offset_of!(Rec, range), o_tag = const offset_of!(Rec, tag), o_flags = const offset_of!(Rec, flags),
    o_nargs = const offset_of!(Rec, nargs), o_head = const offset_of!(Rec, head),
    f_arg = const F_ARG, f_clean = const F_CLEAN, bvar = const BVAR, sort = const SORT, const_ = const CONST,
    app = const APP, lam = const LAM, pi = const PI, let_ = const LET,
);
/// The address of the stamps, which heap.rs makes. `same_places` in pair_run.rs compares it at the start of a run.
const _: () = {
    // a record: 8 bytes a step of an id; its fields
    assert!(NU == 4 && std::mem::size_of::<Rec>() == 32 && E0 == 1 << 31);
    // the stamp of a closed node is written as -1
    assert!(CLOSED == u32::MAX);
    assert!(offset_of!(Rec, mask) == 0 && offset_of!(Rec, a) == 8 && offset_of!(Rec, b) == 12);
    assert!(offset_of!(Rec, c) == 16 && offset_of!(Rec, tag) == 28);
    assert!(offset_of!(Rec, flags) == offset_of!(Rec, tag) + 1 && offset_of!(Rec, nargs) == offset_of!(Rec, tag) + 2);
    assert!(BVAR == 1 && SORT == 2 && CONST == 3 && APP == 4 && PI > APP && LAM > APP && LET > APP);
    // a cell: its type and its value are read as one word
    assert!(offset_of!(Cell, dom) == 0 && offset_of!(Cell, val) == 4 && std::mem::size_of::<Cell>() == 16);
    // range, tag and flags in one word
    assert!(offset_of!(Rec, range) == 26);
    // an environment: 8 bytes a step of its number, `ls` and what is behind it in one word. The number of the context
    // of n cells is EU n + EU. Environments and cells are reached from the slots by a constant of 31 bits
    assert!(EU == 2 && std::mem::size_of::<Env>() == 16 && ctx_env(3) == 3 * EU + EU);
    assert!(CELLS_AT - SLOTS_AT + 16 < 1 << 31 && DEPTH * 4 + 64 <= DOMS_AT - DOWN_AT && CHAIN_AT - SLOTS_AT < 1 << 31);
    // the tables of places in `LKE_A_SPINE` have an entry for each byte
    assert!(offset_of!(Env, off) == 0 && offset_of!(Env, len) == 4 && offset_of!(Env, ls) == 8);
    // what is free, slots and environments, in one word; the length of the chain is a word
    assert!(offset_of!(Clos, etop) == offset_of!(Clos, stop) + 4 && std::mem::size_of::<crate::clo::Chain>() == 8);
    // what `Spine` begins with; the substitution in a head
    assert!(offset_of!(Spine, args) == 0 && offset_of!(Spine, done) == 4 && F_MARK % 8 == 0);
    assert!(std::mem::size_of::<crate::pair::one::Head>() == 128);
    // the kinds of programs in the order of the table of places, of segments
    assert!(ID == 1 && VAR == 2 && ONE == 3 && GEN == 4 && CON == 5 && SRT == 6 && LEV == 7 && STOP == 8);
    assert!(S_FULL == 0 && S_REST == 1 && S_VAR == 2 && S_BIND == 3);
    // A bound variable reached by this walk is below the checked context depth.
    // By how much it moves is i + 1 for a variable i of the context, at most DEPTH. The sum is a place of `BV`, whose
    // words nobody has put an argument in are 0, no node
    assert!(2 * crate::clo::DEPTH - 1 < BVS && BVS * 4 + 32768 < 1 << 31);
};
