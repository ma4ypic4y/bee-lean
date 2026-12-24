//! Engine: a closure written out as a node, in machine code. It gives the node that `e_force_new` and `e_force_ctx` of
//! `engine_inst.rs` give, which stay beside it and do what is rare here (code `C_OLD`). One thing is another way: a
//! `let` value of the context at the head is opened by the loop, not by `e_norm`; both give the term, they may leave
//! other redexes standing inside. The audit and the shadow build judge each entry and the node made of them (`f_judge`).
//!
//! `lke_force`: node n in environment e, no local binders. The slots that n reads are put into the pool, then the memo
//! of the loop is asked where it stands; a miss lays the loop's registers out and goes in behind its question
//! (`lke_enter_*`; `lke_door_*`: before it): nothing is asked twice. The loop returns to who called here. A mask under
//! 256 has a piece of code of its own (`LKE_FPIECE`), any other the loop over its bits (`LKE_FSLOTS`): the same macros,
//! so the same tests.
//! `lke_force_ctx`: node n in the first cells of the context, for `f_ctx` and for a closure met in a slot. Who calls has
//! asked the memo of the context and hands the question over. The cells it reads are compared eight at a time.
//!
//! What makes the answer right:
//!  1. A node with F_WIDE goes the old way, so the mask is exact: every variable it names is there, and no other is read
//!     (`engine_loop.rs`, 1).
//!  2. Every entry the mask names is a node when the loop begins (condition 77): it comes from a slot, from a cell whose
//!     number `cid` agrees with the chain's, from a cell that has its node (`Cell::node`, written with `cid` as in
//!     `e_cell_new`), or from Rust.
//!  3. A closed node stands for itself in a slot because the environment there is a part of the context (`is_ctx`, asked
//!     before), which has no levels to put in.
//!  4. The memo of the context is asked as before (condition 87): node, cell of the lowest variable, no binders; not for
//!     a node with F_WIDE or with more variables than the context there. The loop's own question would be the same one:
//!     its key and its place are handed over, and it writes the answer there.
//!  5. The loop's key, hash and place are those of its `V_ASK`: the window of entries from the lowest variable on, the
//!     node, no binders, the level list if the node has parameters. It is compared word for word.
//!  6. A slot below `own` is never written. Slots from `own` on get the node back, closures only, as `e_force_slot` does
//!     it; an environment with slots on both sides goes the old way.
//!  7. `ptop` stands over the entries while Rust runs: `lke_force_slot`, `lke_force_local`, `lke_force_more`, and the loop
//!     for a closure in a slot, which may call Rust (`LKE_FCALL`); once all entries are there the loop sees to it
//!     (`engine_loop.rs`, 10). `e_deep` is asked in all of them.
//!  8. `left`, the misses a check may have, is counted down in the loop (`V_ROOM`), for a question handed over too.
use crate::clo::*;
use crate::engine::*;
use crate::engine_loop::*;
use crate::heap::*;
use crate::kernel::*;
use std::mem::offset_of;

const C_OLD: u32 = 255;
extern "C" {
    // whole words as arguments: the code uses n, e and len as indices, and nobody promises the upper half of a u32
    // the node in the low half; in the high half 0 (done) or C_OLD: nothing is done
    fn lke_force(k: *mut Kernel, n: u64, e: u64) -> u64;
    // kk local binders; top: over the last open one in `locs`
    fn lke_force_k(k: *mut Kernel, n: u64, e: u64, kk: u64, top: *const (Cl, u32)) -> u64;
    // place, key: the question in the memo of the context, which has said no; over: the place in the chain above the cell
    // of n's lowest variable; nodes: BASE
    fn lke_force_ctx(k: *mut Kernel, place: *const [u32; 4], key: u64, over: u64, nodes: usize) -> u64;
}
/// Slot j of the environment that is being read, built: `e_force_var` for one that needs more than a look.
#[inline(never)]
extern "C" fn lke_force_slot(k: *mut Kernel, j: u32) -> u32 {
    let k = the_kernel(k);
    k.e_deep();
    k.e_force_slot(j)
}
/// Local variable i of the comparison gets its cell (`e_local`). Says where the open binders end now.
#[inline(never)]
extern "C" fn lke_force_local(k: *mut Kernel, i: usize) -> *const (Cl, u32) {
    let k = the_kernel(k);
    k.e_deep();
    k.e_local(k.en.ln - 1 - i);
    unsafe { k.en.locs.as_ptr().add(k.en.ln) }
}
/// Node n in the environment e of the context, which the memo there does not know and the machine code did not do.
#[inline(never)]
extern "C" fn lke_force_more(k: *mut Kernel, n: u32, e: u32) -> u32 {
    let k = the_kernel(k);
    k.e_deep();
    k.e_force_ctx(Cl { n, e, k: 0 })
}

#[cfg(any(audit, shadow))]
thread_local! { static AGAIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) } }
/// Off again also when a question is dropped half way.
#[cfg(any(audit, shadow))]
struct Off;
#[cfg(any(audit, shadow))]
impl Drop for Off {
    fn drop(&mut self) {
        AGAIN.set(false)
    }
}

impl Kernel {
    /// x has no local binders, and x.e is no part of the context (or nobody has looked).
    #[inline(always)]
    pub(crate) fn f_pool(&mut self, n: u32, e: u32) -> u32 {
        // a question that the audit made up may be dropped half way, and nothing can unwind through the machine code
        #[cfg(audit)]
        if crate::engine_audit::MADE_UP.get() {
            return self.e_force_new(Cl { n, e, k: 0 });
        }
        #[cfg(any(audit, shadow))]
        let had = self.ex.neng;
        let y = unsafe { lke_force(self, n as u64, e as u64) };
        #[cfg(any(audit, shadow))]
        let old = (y >> 32) as u32 == C_OLD;
        let y = if y >> 32 == 0 { y as u32 } else { self.e_force_new(Cl { n, e, k: 0 }) };
        #[cfg(any(audit, shadow))]
        if !old {
            self.f_judge(Cl { n, e, k: 0 }, y, had)
        }
        y
    }
    /// x has local binders: a node that reads nothing but them is done as in `f_pool`, any other the old way.
    #[inline(always)]
    pub(crate) fn f_local(&mut self, x: Cl) -> u32 {
        #[cfg(audit)]
        if crate::engine_audit::MADE_UP.get() {
            return self.e_force_new(x);
        }
        #[cfg(any(audit, shadow))]
        let had = self.ex.neng;
        // SAFETY: the first `ln` binders are open, so `locs` has as many (`e_local` indexes with the test)
        let y = unsafe {
            let top = self.en.locs.as_ptr().add(self.en.ln);
            lke_force_k(self, x.n as u64, x.e as u64, x.k as u64, top)
        };
        #[cfg(any(audit, shadow))]
        let old = (y >> 32) as u32 == C_OLD;
        let y = if y >> 32 == 0 { y as u32 } else { self.e_force_new(x) };
        #[cfg(any(audit, shadow))]
        if !old {
            self.f_judge(x, y, had)
        }
        y
    }
    /// An open node in the first `len` cells of the context. Its memo is asked before any variable is looked at: the cell
    /// of the lowest one names every cell below it, so this one number says what all of them stand for, whether `pool`
    /// has their nodes yet or not. The machine code gets the question with its place and does not ask again.
    #[inline(always)]
    pub(crate) fn f_ctx(&mut self, n: u32, len: u32) -> u32 {
        let r = nd(n);
        if r.range as u32 > len || r.flags & F_WIDE != 0 {
            return self.e_force_ctx(Cl { n, e: ctx_env(len as usize), k: 0 });
        }
        let over = len - r.mask.trailing_zeros();
        let (place, key) = unsafe {
            let key = n as u64 | (*self.cl.chain.get_unchecked(over as usize - 1) as u64) << 32;
            (self.en.cm.as_ptr().add(std::arch::x86_64::_mm_crc32_u64(0, key) as usize & ((1 << CMB) - 1)), key)
        };
        if unsafe { (place as *const u64).read() == key && (*place)[2] == 0 } {
            let y = unsafe { (*place)[3] };
            #[cfg(audit)]
            if asks!(self) {
                self.e_ctx_known_again(n, len, y);
            }
            return y;
        }
        // a question that the audit made up may be dropped half way, and nothing can unwind through the machine code
        #[cfg(audit)]
        if crate::engine_audit::MADE_UP.get() {
            return self.e_force_ctx(Cl { n, e: ctx_env(len as usize), k: 0 });
        }
        #[cfg(any(audit, shadow))]
        let had = self.ex.neng;
        let y = unsafe { lke_force_ctx(self, place, key, over as u64, BASE) };
        #[cfg(any(audit, shadow))]
        let old = (y >> 32) as u32 == C_OLD;
        let y = if y >> 32 == 0 { y as u32 } else { self.e_force_ctx(Cl { n, e: ctx_env(len as usize), k: 0 }) };
        #[cfg(any(audit, shadow))]
        if !old {
            self.f_judge(Cl { n, e: ctx_env(len as usize), k: 0 }, y, had)
        }
        y
    }
    /// Audit and shadow build: each entry is what its place says, then the judge of the loop: the recursion over the same
    /// entries, the records made meanwhile, and one entry changed (`l_judge`). The answer is not compared with
    /// `e_force_new`: that one opens a `let` value at the head itself (`e_norm`), the loop by its own rule, and the two
    /// leave other redexes standing inside.
    #[cfg(any(audit, shadow))]
    #[inline(never)]
    fn f_judge(&mut self, x: Cl, y: u32, had: u32) {
        #[cfg(audit)]
        if !asks!(self) {
            return;
        }
        let Cl { n, e, k } = x;
        let (r, v) = (nd(n), *env(e));
        let (l, ls) = (r.range as u32, if r.flags & F_LP != 0 { v.ls } else { 0 });
        if r.tag == BVAR && k > 0 {
            if y != self.en.locs[self.en.ln - 1 - r.a as usize].1 || r.a >= k || y == 0 {
                limit("AUDIT: a local variable is its cell")
            }
            return;
        }
        if l == 0 && ls == 0 {
            if y != n {
                limit("AUDIT: a closed node is itself")
            }
            return;
        }
        self.e_deep();
        let p0 = self.en.ptop;
        let ctx = is_ctx(e) && k == 0;
        let lo = if ctx { v.len - l } else { p0 };
        if !ctx {
            self.en.ptop += l
        }
        for i in (0..l).filter(|&i| r.mask >> i & 1 != 0) {
            let x = self.en.pool[(lo + l - 1 - i) as usize];
            let at = if k > 0 { 0 } else { v.len - 1 - i };
            let right = if k > 0 {
                // the machine code takes no node that reads more than the local binders
                i < k && x != 0 && self.en.locs[self.en.ln - 1 - i as usize].1 == x
            } else if ctx {
                let id = self.cl.chain[at as usize];
                self.en.cid[at as usize] == id && self.cl.cells[id as usize].node == x
            } else if AGAIN.get() {
                true // a slot of a slot that is asked again: it was judged when it was asked first
            } else {
                AGAIN.set(true);
                let off = Off;
                let w = self.e_force_slot(v.off + at);
                drop(off);
                w == x || self.same_term(w, x)
            };
            if !right {
                limit("AUDIT: a slot forced by machine code gave another term")
            }
        }
        let p = unsafe { self.en.pool.as_ptr().add((lo + l) as usize).wrapping_sub(1) };
        self.l_judge(n, p, ls, y, had);
        self.en.ptop = p0;
    }
}

std::arch::global_asm!(r#"
# rdi: the kernel, rbx: n, rbp: e, r8: nodes, r9: the place of variable 0 in the pool, r10: its slot, r11: variables that wait, r12: the chain; rax: - the variable, rcx, rdx, rsi: free
# ---- one slot: node esi and environment ecx from it; its node goes to esi and on to \store, a cell to \cell, all else to \rust; \ctx: the memo of the context does not know it (rdx: its key, rsi: the place, rcx: over its lowest cell)
.macro LKE_FCLO store cell rust ctx
    test esi, esi
    jz \cell
    # a closure: read in the first cells of the context?
    sub ecx, {eu}
    cmp ecx, {deep}
    ja \rust
    shr ecx, 1
    tzcnt rdx, [r8 + rsi*8]
    jc \store
    # Low 16 bits are a lower bound. If inconclusive, fall back to Rust.
    cmp [r8 + rsi*8 + {o_range}], cx
    ja \rust
    test byte ptr [r8 + rsi*8 + {o_flags}], {f_wide}
    jnz \rust
    sub rcx, rdx
    mov edx, [r12 + rcx*4 - 4]
    shl rdx, 32
    or rdx, rsi
    xor esi, esi
    crc32 rsi, rdx
    and esi, {cmask}
    shl esi, 4
    cmp [r12 + rsi + {cm}], rdx
    jne \ctx
    cmp dword ptr [r12 + rsi + {cm} + 8], 0
    jne \ctx
    mov esi, [r12 + rsi + {cm} + 12]
.endm
# the variable of the context at place rcx
.macro LKE_FCELL store rust
    mov edx, [r12 + rcx*4]
    cmp edx, [r12 + rcx*4 + {cids}]
    jne 7f
    mov esi, [r12 + rcx*4 + {pool}]
    jmp \store
7:  # not in place yet: its node if there is one, as `e_cell_new` puts it there
    mov esi, edx
    shl rsi, 4
    mov esi, [r12 + rsi + {cells}]
    test esi, esi
    jz \rust
    mov [r12 + rcx*4 + {cids}], edx
    mov [r12 + rcx*4 + {pool}], esi
    jmp \store
.endm
# the loop does what `f_ctx` lets it do. It may call Rust, so the pool's top goes over the entries meanwhile
.macro LKE_FCALL
    movzx eax, word ptr [r8 + rbx*8 + {o_range}]
    add [rdi + {ptop}], eax
    push rdi
    push r9
    push r10
    lea rsi, [r12 + rsi + {cm}]
    call .Lctx_in
    pop r10
    pop r9
    pop rdi
    movzx esi, word ptr [r8 + rbx*8 + {o_range}]
    sub [rdi + {ptop}], esi
    mov esi, eax
    test eax, eax
.endm
# ---- the slots one after the other
.macro LKE_FSLOTS own
.Lvar\@:
    tzcnt rax, r11
    neg rax
    mov esi, [r10 + rax*8]
    mov ecx, [r10 + rax*8 + 4]
    LKE_FCLO .Lsto\@ .Lcell\@ .Lrust\@ .Lctx\@
.Lsto\@:
.if \own
    mov [r10 + rax*8], rsi
.endif
.Lput\@:
    mov [r9 + rax*4], esi
    blsr r11, r11
    jnz .Lvar\@
    # the loop's question (`.Le1`, `.Lmix`): eight entries from the lowest variable on, if it reads no other
    tzcnt rcx, [r8 + rbx*8]
    shrx rax, [r8 + rbx*8], rcx
    LKE_FLEV
    cmp rax, 255
    ja .Lforce_loop
    shl eax, 5
    neg rcx
    vmovdqu ymm0, [r9 + rcx*4 - 28]
    vpand ymm0, ymm0, [r11 + rax - {masks}]
    LKE_FASK .Lforce_miss
.Lcell\@:
    LKE_FCELL .Lput\@ .Lrust\@
.Lctx\@:
    push r11
    push rax
    LKE_FCALL
    pop rcx
    pop r11
    jz 9f
    mov rax, rcx
    jmp .Lsto\@
9:  push r11
    push rcx
    call .Lforce_more
    pop rax
    pop r11
    jmp .Lsto\@
.Lrust\@:
    push r11
    push rax
    call .Lforce_rust
    pop rax
    pop r11
    jmp .Lput\@
.endm
# the level list for the key into esi, the memo's address into r11
.macro LKE_FLEV
    mov esi, [r12 + rbp*8 + {envs} + {e_ls}]
    test byte ptr [r8 + rbx*8 + {o_flags}], {f_lp}
    jnz .Llv\@
    xor esi, esi
.Llv\@:
    movabs r11, {imt}
.endm
# ymm0: the entries, esi: the level list. The loop's question: `V_PLACE` and `V_SAME`
.macro LKE_FASK miss
    mov rbp, rsi
    shl rbp, 38
    add rbp, rbx
    mov rdx, [r11 + {s_hash}]
    vmovdqu [rsp - 32], ymm0
    mulx rax, rax, rbp
    crc32 rax, qword ptr [rsp - 16]
    crc32 rax, qword ptr [rsp - 8]
    and eax, {imask}
    cmp [r11 + rax + 32], rbp
    jne \miss
    vpxor ymm1, ymm0, [r11 + rax]
    vptest ymm1, ymm1
    jnz \miss
    mov eax, [r11 + rax + 40]
    pop r12
    pop rbp
    pop rbx
    vzeroupper
    ret
.endm
# ---- a piece for each mask under 256: its slots stand at fixed places, one after the other, without a loop, and the question knows its window. The same tests as above. r9: the pool's top, the place of the highest variable
.macro LKE_FPIECE m
.Lpiece_\m:
    .set LKE_TOP, 0
    .set LKE_LOW, 0
    .irpc i, 01234567
    .if (\m >> \i) & 1
    .set LKE_TOP, \i
    .endif
    .endr
    .irpc i, 76543210
    .if (\m >> \i) & 1
    .set LKE_LOW, \i
    .endif
    .endr
    .irpc i, 01234567
    .if (\m >> \i) & 1
    mov esi, [r10 - 8*\i]
    mov ecx, [r10 - 8*\i + 4]
    LKE_FCLO .Lput_\m\()_\i .Lcell_\m\()_\i .Lrust_\m\()_\i .Lctx_\m\()_\i
.Lput_\m\()_\i:
    mov [r9 + 4*(LKE_TOP - \i)], esi
    .endif
    .endr
    LKE_FLEV
    vmovdqu ymm0, [r9 + 4*(LKE_TOP - LKE_LOW) - 28]
    vpand ymm0, ymm0, [r11 + 32*(\m >> LKE_LOW) - {masks}]
    LKE_FASK .Lforce_miss_top
    .irpc i, 01234567
    .if (\m >> \i) & 1
.Lcell_\m\()_\i:
    LKE_FCELL .Lput_\m\()_\i .Lrust_\m\()_\i
.Lctx_\m\()_\i:
    LKE_FCALL
    jnz .Lput_\m\()_\i
    mov rcx, -\i
    call .Lforce_more
    jmp .Lput_\m\()_\i
.Lrust_\m\()_\i:
    mov rax, -\i
    call .Lforce_rust
    jmp .Lput_\m\()_\i
    .endif
    .endr
.endm
# what the loop has in its registers (`V_LOAD`), and where the kernel is. r14: the memo
.macro LKE_FREGS
    mov [r14 + {s_eng}], rdi
    mov r10d, [rdi + {neng}]
    mov r11, [r14 + {s_amask}]
    movabs rdi, {atab_at}
    mov rdx, [r14 + {s_hash}]
    vmovdqa ymm6, [r14 + {s_keep}]
    vmovdqa ymm7, [r14 + {s_selx}]
.endm
    .globl lke_force
    .p2align 6
lke_force:
    movabs r8, {nodes}
    mov r11, [r8 + rsi*8]
    test r11, r11
    jz .Lforce_closed
    test byte ptr [r8 + rsi*8 + {o_flags}], {f_wide}
    jnz .Lforce_old
    push rbx
    push rbp
    push r12
    mov ebx, esi
    mov ebp, edx
    movabs r12, {chain}
    mov ecx, [r12 + rbp*8 + {envs} + {e_off}]
    add ecx, [r12 + rbp*8 + {envs} + {e_len}]
    lea r10, [r12 + rcx*8 + {slots} - 8]
    # as `e_norm`: a lambda or a variable that stands at the head goes the old way
    mov eax, [r8 + rbx*8 + {o_head}]
    cmp byte ptr [r8 + rax*8 + {o_tag}], {bvar}
    je .Lforce_head
.Lforce_go:
    mov eax, [rdi + {ptop}]
    cmp eax, {pmax}
    ja .Lforce_back
    cmp ecx, [rdi + {own}]
    ja .Lforce_own
    lea r9, [r12 + rax*4 + {pool}]
    cmp r11, 256
    jae .Lforce_far
    jmp qword ptr [r11*8 + .Lpieces]
.Lforce_far:
    movzx eax, word ptr [r8 + rbx*8 + {o_range}]
    lea r9, [r9 + rax*4 - 4]
    LKE_FSLOTS 0
.Lforce_own:
    # slots of the engine keep their answers. An environment lies on one side of `own` whole; if not, the old way
    mov edx, [rdi + {own}]
    cmp [r12 + rbp*8 + {envs} + {e_off}], edx
    jb .Lforce_back
    movzx edx, word ptr [r8 + rbx*8 + {o_range}]
    add eax, edx
    lea r9, [r12 + rax*4 + {pool} - 4]
    LKE_FSLOTS 1
    .irp h, 0,1,2,3,4,5,6,7,8,9,a,b,c,d,e,f
    .irp l, 0,1,2,3,4,5,6,7,8,9,a,b,c,d,e,f
    LKE_FPIECE 0x\h\l
    .endr
    .endr
    .pushsection .data.rel.ro.lke_force, "aw", @progbits
    .p2align 3
.Lpieces:
    .irp h, 0,1,2,3,4,5,6,7,8,9,a,b,c,d,e,f
    .irp l, 0,1,2,3,4,5,6,7,8,9,a,b,c,d,e,f
    .quad .Lpiece_0x\h\l
    .endr
    .endr
    .popsection
    # Rust does the slot of variable -rax and writes it back where that is allowed; its node goes to esi. The stack is aligned at the call: three words and the return address
.Lforce_rust:
    push rdi
    push r9
    push r10
    movzx ecx, word ptr [r8 + rbx*8 + {o_range}]
    add [rdi + {ptop}], ecx
    lea rsi, [r10 + rax*8 - ({slots})]
    sub rsi, r12
    shr rsi, 3
    call {slot}
    jmp 1f
    # the old way for the slot of variable -rcx
.Lforce_more:
    push rdi
    push r9
    push r10
    movzx edx, word ptr [r8 + rbx*8 + {o_range}]
    add [rdi + {ptop}], edx
    mov esi, [r10 + rcx*8]
    mov edx, [r10 + rcx*8 + 4]
    call {more}
1:  mov esi, eax
    pop r10
    pop r9
    pop rdi
    movabs r8, {nodes}
    movzx ecx, word ptr [r8 + rbx*8 + {o_range}]
    sub [rdi + {ptop}], ecx
    ret
    # ---- not in the memo: into the loop behind its question, which stands in rbp (key word), rax (place), ymm0 (window)
.Lforce_miss_top:
    movzx ecx, word ptr [r8 + rbx*8 + {o_range}]
    lea r9, [r9 + rcx*4 - 4]
.Lforce_miss:
    push r13
    push r14
    push r15
    mov r14, r11
    xor r13d, r13d
    LKE_FREGS
    test esi, esi
    jnz 1f
    xor r15d, r15d
    jmp lke_enter_plain
1:  mov r12, rsi
    shl r12, 32
    mov r15, rsi
    shl r15, 38
    jmp lke_enter_levels
.Lforce_loop:
    # more than a window: the loop asks
    push r13
    push r14
    push r15
    mov r14, r11
    xor r13d, r13d
    LKE_FREGS
    test esi, esi
    jnz 1f
    xor r15d, r15d
    jmp lke_door_plain
1:  mov r12, rsi
    shl r12, 32
    mov r15, rsi
    shl r15, 38
    jmp lke_door_levels
.Lforce_head:
    cmp eax, ebx
    je .Lforce_back
    mov eax, [r8 + rax*8 + 8]
    neg rax
    mov eax, [r10 + rax*8]
    test eax, eax
    jz .Lforce_go
    cmp byte ptr [r8 + rax*8 + {o_tag}], {bvar}
    je .Lforce_back
    cmp byte ptr [r8 + rax*8 + {o_tag}], {lam}
    jne .Lforce_go
.Lforce_back:
    pop r12
    pop rbp
    pop rbx
.Lforce_old:
    movabs rax, {c_old} << 32
    ret
    # ---- local binders. rcx: how many, r8: over the last one in `locs`. A node that reads nothing else needs no look at its environment but for the levels, and no look at its head: a local variable has no value
    .globl lke_force_k
    .p2align 6
lke_force_k:
    mov r10, r8
    movabs r8, {nodes}
    mov r11, [r8 + rsi*8]
    test r11, r11
    jz .Lforce_closed
    movzx eax, word ptr [r8 + rsi*8 + {o_range}]
    cmp eax, ecx
    ja .Lforce_old
    # tag and flags in one word
    movzx ecx, word ptr [r8 + rsi*8 + {o_tag}]
    test ecx, {f_wide} << 8
    jnz .Lforce_old
    cmp cl, {bvar}
    je .Llocal_var
    push rbx
    push rbp
    push r12
    mov ebx, esi
    mov ebp, edx
    movabs r12, {chain}
    mov ecx, [rdi + {ptop}]
    cmp ecx, {pmax}
    ja .Lforce_back
    add ecx, eax
    lea r9, [r12 + rcx*4 + {pool} - 4]
.Llocal_next:
    tzcnt rax, r11
    neg rax
    lea rcx, [rax + rax]
    mov esi, [r10 + rcx*8 + {l_cell} - 16]
    test esi, esi
    jz .Llocal_new
    mov [r9 + rax*4], esi
    blsr r11, r11
    jnz .Llocal_next
    tzcnt rcx, [r8 + rbx*8]
    shrx rax, [r8 + rbx*8], rcx
    LKE_FLEV
    cmp rax, 255
    ja .Lforce_loop
    shl eax, 5
    neg rcx
    vmovdqu ymm0, [r9 + rcx*4 - 28]
    vpand ymm0, ymm0, [r11 + rax - {masks}]
    LKE_FASK .Lforce_miss
.Llocal_new:
    # no cell yet: Rust makes it, and the place is read again. Seven words are on the stack; the eighth is for its alignment
    push rdi
    push r9
    push r11
    push r11
    movzx edx, word ptr [r8 + rbx*8 + {o_range}]
    add [rdi + {ptop}], edx
    neg rax
    mov rsi, rax
    call {local}
    mov r10, rax
    pop r11
    pop r11
    pop r9
    pop rdi
    movabs r8, {nodes}
    movzx edx, word ptr [r8 + rbx*8 + {o_range}]
    sub [rdi + {ptop}], edx
    jmp .Llocal_next
.Llocal_var:
    mov eax, [r8 + rsi*8 + 8]
    neg rax
    add rax, rax
    mov eax, [r10 + rax*8 + {l_cell} - 16]
    test eax, eax
    jz .Lforce_old
    ret
.Lforce_closed:
    test esi, esi
    jz .Lforce_old
    test byte ptr [r8 + rsi*8 + {o_flags}], {f_lp}
    jz 1f
    test edx, edx
    jz 1f
    movabs rcx, {chain}
    cmp dword ptr [rcx + rdx*8 + {envs} + {e_ls}], 0
    jne .Lforce_old
1:  mov eax, esi
    ret

# rdi: the kernel, rsi: the place of the question in the memo of the context, rdx: its key (cell << 32 | n), rcx: over the lowest variable's place in the chain, r8: nodes
.macro LKE_FCTX rust
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
.if \rust
    movabs r12, {chain}
.endif
    mov ebx, edx
    cmp byte ptr [r8 + rbx*8 + {o_tag}], {bvar}
    je .Lctx_old
    movabs r14, {imt}
    tzcnt r9, [r8 + rbx*8]
    shrx rax, [r8 + rbx*8], r9
    add r9, rcx
    # the cells it reads, eight at a time from the lowest variable on
1:  movzx r10d, al
    shl r10d, 5
    vmovdqu ymm0, [r12 + rcx*4 - 32]
    vpcmpeqd ymm0, ymm0, [r12 + rcx*4 - 32 + {cids}]
    vptest ymm0, [r14 + r10 - {masks}]
    jnc 2f
3:  sub rcx, 8
    shr rax, 8
    jnz 1b
    lea r15, [r12 + r9*4 + {cids} - 4]
    lea r9, [r12 + r9*4 + {pool} - 4]
    # into the loop behind its question: key and place
    mov r12, [r14 + {s_cm}]
    mov rax, rdx
    mov rcx, rsi
    sub rcx, r12
    xor r13d, r13d
    LKE_FREGS
    jmp lke_enter_context
2:  # cells not in place: their nodes if there are any, as `e_cell_new` puts them there
    vpandn ymm1, ymm0, [r14 + r10 - {masks}]
    vmovmskps r11d, ymm1
4:  tzcnt r10d, r11d
    lea r10, [rcx + r10 - 8]
    mov ebp, [r12 + r10*4]
    mov r13d, ebp
    shl r13, 4
    mov r13d, [r12 + r13 + {cells}]
    test r13d, r13d
    jz .Lctx_old
    mov [r12 + r10*4 + {cids}], ebp
    mov [r12 + r10*4 + {pool}], r13d
    blsr r11d, r11d
    jnz 4b
    jmp 3b
.endm
    .p2align 6
.Lctx_in:
    LKE_FCTX 0
    .globl lke_force_ctx
    .p2align 6
lke_force_ctx:
    LKE_FCTX 1
.Lctx_old:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    vzeroupper
    movabs rax, {c_old} << 32
    ret
"#,
    nodes = const BASE, chain = const CHAIN_AT, envs = const ENVS_AT as i64 - CHAIN_AT as i64, slots = const SLOTS_AT as i64 - CHAIN_AT as i64, cids = const CID_AT - CHAIN_AT, pool = const POOL_AT as i64 - CHAIN_AT as i64, imt = const IMT,
    masks = const MASKS, eu = const EU, deep = const DEPTH as u32 * EU, cmask = const (1u32 << CMB) - 1, pmax = const PMAX, imask = const IMASK, c_old = const C_OLD,
    atab_at = const ATAB_AT, neng = const offset_of!(Kernel, ex.neng),
    e_off = const offset_of!(Env, off), e_len = const offset_of!(Env, len), e_ls = const offset_of!(Env, ls),
    o_range = const offset_of!(Rec, range), o_tag = const offset_of!(Rec, tag), o_flags = const offset_of!(Rec, flags), o_head = const offset_of!(Rec, head),
    cm = const CM_AT - CHAIN_AT, own = const offset_of!(Kernel, en.own), ptop = const offset_of!(Kernel, en.ptop), slot = sym lke_force_slot, more = sym lke_force_more, local = sym lke_force_local, l_cell = const offset_of!((Cl, u32), 1), cells = const CELLS_AT + offset_of!(Cell, node) - CHAIN_AT,
    s_hash = const so(offset_of!(Side, hash)), s_eng = const so(offset_of!(Side, eng)), s_cm = const so(offset_of!(Side, cm)),
    s_amask = const so(offset_of!(Side, amask)), s_keep = const so(offset_of!(Side, keep)), s_selx = const so(offset_of!(Side, selx)),
    f_lp = const F_LP, f_wide = const F_WIDE, bvar = const BVAR, lam = const LAM,
);
const _: () = assert!(EU == 2 && std::mem::size_of::<Env>() == 16 && F_LP == 1 && NU == 4);
const _: () = assert!(std::mem::size_of::<(Cl, u32)>() == 16);
const _: () = assert!(offset_of!(Rec, flags) == offset_of!(Rec, tag) + 1 && offset_of!(Rec, tag) == offset_of!(Rec, range) + 2 && offset_of!(Rec, flags) == offset_of!(Rec, range) + 3 && offset_of!(Rec, a) == 8);

// a cell is 16 bytes, and all of them are reached from the chain with a displacement
const _: () = assert!(std::mem::size_of::<Cell>() == 16 && CELLS_AT > CHAIN_AT && CELLS_AT + 16 - CHAIN_AT < 1 << 31);
// the place of the lowest variable's window ends inside the walls before both tables
const _: () = assert!(CM_AT - CHAIN_AT + (16 << CMB) < 1 << 31 && CHAIN_AT - SLOTS_AT < 1 << 31 && CHAIN_AT.abs_diff(POOL_AT) < 1 << 31);
