//! The run of a program in machine code.
//!
//! `lke_pair_block` goes through nodes of the file and settles the own check of each application (`F_ARG`), and F_CLEAN
//! with it. It does itself what is frequent, and for the rest it calls `plain`, `miss` or `settled` of `pair.rs` at that node.
//!
//! What a program is stands in `pair_code.rs`, and so does the plain twin of this code (`run_plain`). In the audit build
//! each question, the judge's wrong ones too, is asked both ways (`twin_block`).
//!
//! What it must keep, as the plain twin does: a word is a td only when F_TD says so; the levels are read only when all
//! terms hold; all blocks of a program are looked at before a yes.
//!
//! **The front** (`LKE_PB_FRONT`) looks at eight nodes side by side and says of each where it goes (`.Lpb_go_to`):
//! 1. A lane with nothing to do is passed over for good: an application whose function's type is no manifest Pi (c of the
//!    node is 0) or whose argument has no td and is no sort or literal; a binder with a part that is not clean.
//! 2. A question goes to the run of its entry in `CACHE`, both halves of whose key were compared; without one, to MISS.
//!    Tags that have no F_TD are never questions (`.Lpb_arg`): `let`, projections and numbers use c for something else.
//! 3. F_CLEAN of a node needs the flags of its two parts at its turn. A part from before these eight nodes is done:
//!    not clean now is not clean ever. A part among the eight may still
//!    become clean, so such a node goes to `.Lpb_may`, which reads the flags at its turn: in the order of the nodes.
//!    `.Lpb_may` writes F_CLEAN before the answer is known. So whatever ends in "not known" takes it away again
//!    (`.Lpb_no`, each stop).
//! 4. What the front has found holds as long as no entry of `CACHE` gets another key. `program` and `forget` say so in
//!    `FRONT.moved`, and a new front begins behind the node (or at it).
//!    A single insertion in miss can also be validated locally. Both direct hits and hits through
//!    .Lpb_may have the entry in .Lpb_found. A future miss still checks the full key in Rust.
//! 5. The last eight of a part may be fewer: what lies behind the end is read and cut out of the mask.
//!
//! A gather takes a word for a number with a sign (`BELOW`), and it needs a register of ones each time, which it
//! leaves empty. Any 32 bits may be read as the number of a node.
//!
//! Registers: r9 the nodes; r12 the stamps; r13 the window; rbp the end of the nodes, r15 where the front's eight are,
//! seen from 256 bytes before it, r14d the lanes that are left, four bits each; rbx the node's distance from the end in bytes
//! (below 0); rdi f and rsi x, which each program loads itself; rdx the program;
//! ymm15 `SIG` in each word; ymm6 is 0 as long as all terms hold; ymm7 the numbers of the heads' records.
use super::code::*;
use crate::heap::*;
use crate::kernel::Kernel;

/// Why the loop stopped, for a caller that gave no kernel. END: no node is left. OTHER: this node is for the plain code. MISS: its pair has no program
/// yet. REST: the terms of its program hold, the levels are left (`rest`, `small_levels`). LIFTS: the levels hold too,
/// lifted terms are left.
pub const END: u64 = 0;
pub const OTHER: u64 = 1;
pub const LIFTS: u64 = 2;
pub const MISS: u64 = 3;
pub const REST: u64 = 4;
/// So many layers have code of their own for each number of them.
pub const VISITS: usize = 24;
extern "C" {
    /// end: the record behind the last node; from: where the first one is, seen from there, in bytes. With a kernel it goes
    /// on to the end: what it does not do itself it has done by `plain`, `miss` or `settled` in `pair.rs`. Without one (0) it
    /// stops there: the reason in the lowest 5 bits, above them how many nodes there are from here to the end (below 0).
    pub fn lke_pair_block(end: *mut Rec, from: i64, k: *mut Kernel) -> i64;
}
#[allow(non_upper_case_globals)]
mod places {
    extern "C" {
        pub static lke_pair_visits: [u64; super::VISITS + 2];
        pub static lke_pair_terms: [u64; 128];
        pub static lke_pair_levels: [u64; 5];
        pub static lke_pair_small: [u64; 50];
        pub static lke_pair_ways: [u64; 8];
    }
}
/// Addresses in the machine code: for a program with so many layers (the last one: more); for so many blocks of terms
/// (`s`, `k`, `c` up to 3, `o` up to 1); for so many blocks of levels (0: level operations, or more blocks); for a small
/// program; then yes, lifted terms, more blocks of terms, no; and where the front sends a node: no program, both parts may be
/// clean, a binder, plain code.
pub use places::{
    lke_pair_levels as LKE_PAIR_LEVELS, lke_pair_small as LKE_PAIR_SMALL, lke_pair_terms as LKE_PAIR_TERMS,
    lke_pair_visits as LKE_PAIR_VISITS, lke_pair_ways as LKE_PAIR_WAYS,
};
/// What the machine code and `pair.rs` tell each other. Offsets stand in the code.
#[repr(C)]
pub struct Front {
    /// not 0: an entry of `CACHE` has changed, so what the front knows of its eight nodes no longer holds
    pub moved: u32,
    /// the id of the first of the front's eight
    pub id: u32,
}
pub static mut FRONT: Front = Front { moved: 0, id: 0 };
std::arch::global_asm!(
    // the cells named at \at bring their words to \to
    ".macro LKE_PB_CELLS at, to",
    "  vpmovzxwd ymm0, xmmword ptr [\\at]",
    "  vpcmpeqd ymm2, ymm2, ymm2",
    "  vpgatherdd \\to, dword ptr [r13 + ymm0*4], ymm2",
    ".endm",
    // the result of a block, \to: into ymm6, or on top of what is there
    ".macro LKE_PB_ON first, l, r",
    ".if \\first",
    "  vpxor ymm6, \\l, \\r",
    ".else",
    "  vpxor ymm3, \\l, \\r",
    "  vpor ymm6, ymm6, ymm3",
    ".endif",
    ".endm",
    // eight nodes in cells have the kind and number of arguments that stand there
    ".macro LKE_PB_S at, first",
    "  LKE_PB_CELLS \\at, ymm1",
    "  vpcmpeqd ymm2, ymm2, ymm2",
    "  vpgatherdd ymm3, dword ptr [r9 + ymm1*8 + 28], ymm2",
    "  vpand ymm3, ymm3, ymm15",
    "  LKE_PB_ON \\first, ymm3, \"ymmword ptr [\\at + 16]\"",
    ".endm",
    // eight cells have the words that stand there
    ".macro LKE_PB_K at, first",
    "  LKE_PB_CELLS \\at, ymm1",
    "  LKE_PB_ON \\first, ymm1, \"ymmword ptr [\\at + 16]\"",
    ".endm",
    // eight pairs of cells, with a constant each
    ".macro LKE_PB_C at, first",
    "  LKE_PB_CELLS \\at, ymm1",
    "  LKE_PB_CELLS \\at + 16, ymm3",
    "  vpxor ymm3, ymm3, ymm1",
    "  LKE_PB_ON \\first, ymm3, \"ymmword ptr [\\at + 32]\"",
    ".endm",
    // eight applications with so many arguments more than the node in the other cell
    ".macro LKE_PB_O at, first",
    "  LKE_PB_CELLS \\at, ymm1",
    "  vpcmpeqd ymm2, ymm2, ymm2",
    "  vpgatherdd ymm4, dword ptr [r9 + ymm1*8 + 28], ymm2",
    "  LKE_PB_CELLS \\at + 16, ymm1",
    "  vpcmpeqd ymm2, ymm2, ymm2",
    "  vpgatherdd ymm3, dword ptr [r9 + ymm1*8 + 28], ymm2",
    "  vpand ymm4, ymm4, ymm15",
    "  vpand ymm3, ymm3, ymmword ptr [rip + .Lpb_nargs]",
    "  vpaddd ymm3, ymm3, ymmword ptr [\\at + 32]",
    "  LKE_PB_ON \\first, ymm3, ymm4",
    "  vpcmpeqd ymm4, ymm4, ymmword ptr [rip + .Lpb_full]", // nobody has counted them
    "  vpor ymm6, ymm6, ymm4",
    ".endm",
    // eight equalities of levels; not 0: some do not hold as they are
    ".macro LKE_PB_V at",
    "  LKE_PB_CELLS \\at, ymm1",
    "  vpaddd ymm1, ymm1, ymmword ptr [\\at + 16]",
    "  vpcmpeqd ymm2, ymm2, ymm2",
    "  vpgatherdd ymm3, dword ptr [r13 + ymm1*4], ymm2",
    "  vpshufb ymm1, ymm7, ymmword ptr [\\at + 48]",
    "  vpaddd ymm1, ymm1, ymmword ptr [\\at + 80]",
    "  vpcmpeqd ymm2, ymm2, ymm2",
    "  vpgatherdd ymm4, dword ptr [r13 + ymm1*4], ymm2",
    "  vpxor ymm3, ymm3, ymm4",
    "  vpxor ymm3, ymm3, ymmword ptr [\\at + 112]",
    "  vptest ymm3, ymm3",
    "  jnz .Lpb_rest",
    ".endm",
    // four nodes in cells bring their words a and b to the cells of layer \t
    ".macro LKE_PB_LAYER from, to",
    "  vpmovzxwd xmm0, qword ptr [\\from]",
    "  vpcmpeqd xmm2, xmm2, xmm2",
    "  vpgatherdd xmm1, dword ptr [r13 + xmm0*4], xmm2",
    "  vpcmpeqd ymm2, ymm2, ymm2",
    "  vpgatherdq ymm3, qword ptr [r9 + xmm1*8 + 8], ymm2",
    "  vmovdqa ymmword ptr [\\to], ymm3",
    ".endm",
    // layer 0: f and x themselves
    ".macro LKE_PB_FIRST",
    "  mov edi, dword ptr [rbp + rbx + 8]",
    "  mov esi, dword ptr [rbp + rbx + 12]",
    "  mov rax, qword ptr [r9 + rdi*8 + 8]",
    "  mov qword ptr [r13], rax",
    "  mov rax, qword ptr [r9 + rsi*8 + 8]",
    "  mov qword ptr [r13 + 8], rax",
    ".endm",
    ".macro LKE_PB_VISITS n",
    ".balign 16",
    ".Lpb_v\\n:",
    "  LKE_PB_FIRST",
    ".irp t, 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24",
    ".if \\t <= \\n",
    "  LKE_PB_LAYER rdx-8*(\\n+1-\\t), r13+32*\\t",
    ".endif",
    ".endr",
    "  jmp qword ptr [rdx]",
    ".endm",
    // \s, \k, \c, \o blocks of terms, one kind behind the other
    ".macro LKE_PB_TERMS s, k, c, o",
    ".Lpb_t\\s\\()\\k\\()\\c\\()\\o:",
    ".if \\s + \\k + \\c + \\o > 0",
    ".irp i, 0,1,2",
    ".if \\i < \\s",
    "  LKE_PB_S rdx+{DATA}+48*\\i, (\\i == 0)",
    ".endif",
    ".endr",
    ".irp i, 0,1,2",
    ".if \\i < \\k",
    "  LKE_PB_K rdx+{DATA}+48*(\\s+\\i), (\\s + \\i == 0)",
    ".endif",
    ".endr",
    ".irp i, 0,1,2",
    ".if \\i < \\c",
    "  LKE_PB_C rdx+{DATA}+48*(\\s+\\k)+64*\\i, (\\s + \\k + \\i == 0)",
    ".endif",
    ".endr",
    ".if \\o > 0",
    "  LKE_PB_O rdx+{DATA}+48*(\\s+\\k)+64*\\c, (\\s + \\k + \\c == 0)",
    ".endif",
    "  vptest ymm6, ymm6",
    "  jnz .Lpb_no",
    ".endif",
    "  jmp qword ptr [rdx + 8]",
    ".endm",
    // the numbers of the records of both heads; r8: the level operations, the level blocks behind them
    ".macro LKE_PB_HEADS",
    "  mov eax, dword ptr [r9 + rdi*8 + 20]",
    "  mov ecx, dword ptr [r9 + rsi*8 + 20]",
    "  vmovd xmm7, dword ptr [r12 + rax]",
    "  vpinsrd xmm7, xmm7, dword ptr [r12 + rcx], 1",
    "  vmovq qword ptr [r13 + 4*{C_HEAD}], xmm7",
    "  vpbroadcastq ymm7, xmm7",
    "  mov r8d, dword ptr [rdx + 24]",
    ".endm",
    ".macro LKE_PB_LEVELS n",
    ".Lpb_l\\n:",
    "  LKE_PB_HEADS",
    ".irp i, 0,1,2,3",
    ".if \\i < \\n",
    "  LKE_PB_V r8+144*\\i",
    ".endif",
    ".endr",
    "  jmp qword ptr [rdx + 16]",
    ".endm",
    // the last \n arguments of the spine at \reg, from the end, in \x
    ".macro LKE_PB_ARGS reg, x, n",
    ".if \\n > 0",
    "  vmovd \\x, dword ptr [r9 + \\reg*8 + 12]",
    ".endif",
    ".if \\n > 1",
    "  mov eax, dword ptr [r9 + \\reg*8 + 8]",
    "  vpinsrd \\x, \\x, dword ptr [r9 + rax*8 + 12], 1",
    ".endif",
    ".if \\n > 2",
    "  mov eax, dword ptr [r9 + rax*8 + 8]",
    "  vpinsrd \\x, \\x, dword ptr [r9 + rax*8 + 12], 2",
    ".endif",
    ".if \\n > 3",
    "  mov eax, dword ptr [r9 + rax*8 + 8]",
    "  vpinsrd \\x, \\x, dword ptr [r9 + rax*8 + 12], 3",
    ".endif",
    ".endm",
    // a small program, see `Small`: \f, \x arguments, with levels or without
    ".macro LKE_PB_SMALL f, x, lv",
    ".Lpb_s\\lv\\()\\f\\()\\x:",
    ".if \\f + \\lv > 0",
    "  mov edi, dword ptr [rbp + rbx + 8]",
    ".endif",
    ".if \\x + \\lv > 0",
    "  mov esi, dword ptr [rbp + rbx + 12]",
    ".endif",
    ".if \\f + \\x > 0",
    "  LKE_PB_ARGS rdi, xmm0, \\f",
    "  LKE_PB_ARGS rsi, xmm1, \\x",
    ".if \\f > 0",
    "  vpshufb xmm0, xmm0, xmmword ptr [rdx]",
    ".endif",
    ".if \\x > 0",
    "  vpshufb xmm1, xmm1, xmmword ptr [rdx + 16]",
    ".endif",
    ".if \\f * \\x > 0",
    "  vpxor xmm0, xmm0, xmm1",
    ".endif",
    ".if \\f > 0",
    "  vpxor xmm0, xmm0, xmmword ptr [rdx + 32]",
    ".else",
    "  vpxor xmm0, xmm1, xmmword ptr [rdx + 32]",
    ".endif",
    "  vptest xmm0, xmm0",
    ".if \\lv",
    "  jnz .Lpb_no",
    ".else",
    "  jz .Lpb_yes",
    "  jmp .Lpb_no",
    ".endif",
    ".endif",
    ".if \\lv",
    "  mov eax, dword ptr [r9 + rdi*8 + 20]",
    "  mov ecx, dword ptr [r9 + rsi*8 + 20]",
    "  mov eax, dword ptr [r12 + rax]",
    "  mov ecx, dword ptr [r12 + rcx]",
    "  shl eax, 7",
    "  shl ecx, 7",
    "  vpmovzxbd ymm0, qword ptr [rdx + 48]",
    "  vpcmpeqd ymm2, ymm2, ymm2",
    "  vpgatherdd ymm3, dword ptr [rax + ymm0*4 + {HEADS}], ymm2",
    "  vpmovzxbd ymm0, qword ptr [rdx + 56]",
    "  vpcmpeqd ymm2, ymm2, ymm2",
    "  vpgatherdd ymm4, dword ptr [rcx + ymm0*4 + {HEADS}], ymm2",
    "  vpxor ymm3, ymm3, ymm4",
    "  vpxor ymm3, ymm3, ymmword ptr [rdx + 64]",
    "  vptest ymm3, ymm3",
    "  jz .Lpb_yes",
    "  jmp .Lpb_rest",
    ".elseif \\f + \\x == 0", // no such program: it would be always equal
    "  jmp .Lpb_no",
    ".endif",
    ".endm",
    // so many blocks, one after the other; r8 goes on
    ".macro LKE_PB_LOOP what, count, size",
    "  movzx ecx, byte ptr [rdx + \\count]",
    "  test ecx, ecx",
    "  jz 3f",
    "2:",
    "  \\what r8, 0",
    "  add r8, \\size",
    "  dec ecx",
    "  jnz 2b",
    "3:",
    ".endm",
    // a word of each lane: \\at names it by an index in a vector
    ".macro LKE_PB_G to, at:vararg",
    "  vpcmpeqd ymm2, ymm2, ymm2",
    "  vpgatherdd \\to, dword ptr [\\at], ymm2",
    ".endm",
    // the eight nodes at r15; \\cut: some of them lie behind the end
    ".macro LKE_PB_FRONT cut",
    "  lea r8, [rbp + r15 - 256]",
    "  vmovdqa ymm0, ymmword ptr [rip + .Lpb_records]",
    "  add dword ptr [{FRONT} + 4], 32",
    "  vpbroadcastd ymm1, dword ptr [{FRONT} + 4]", // the first one's id
    "  LKE_PB_G ymm3, r8 + ymm0 + 28",
    "  LKE_PB_G ymm4, r8 + ymm0 + 16",
    "  LKE_PB_G ymm5, r8 + ymm0 + 12",
    "  LKE_PB_G ymm6, r8 + ymm0 + 8",
    "  LKE_PB_G ymm7, r9 + ymm5*8 + 28",
    "  LKE_PB_G ymm8, r9 + ymm5*8 + 16",
    "  LKE_PB_G ymm9, r9 + ymm6*8 + 28",
    "  vmovdqa ymm10, ymmword ptr [rip + .Lpb_own]",
    "  vpshufb ymm10, ymm10, ymm3",
    "  vpor ymm11, ymm7, ymm10", // what is no application asks for place 15
    "  vmovdqa ymm12, ymmword ptr [rip + .Lpb_arg]",
    "  vpshufb ymm12, ymm12, ymm11",
    "  vpminud ymm4, ymm4, ymm8", // both types are known
    "  vpcmpeqd ymm4, ymm4, ymmword ptr [rip + .Lpb_zero]",
    "  vpandn ymm4, ymm4, ymmword ptr [rip + .Lpb_bit6]",
    "  vpaddb ymm12, ymm12, ymm4",
    "  vpcmpgtd ymm13, ymm1, ymm6", // a part from before these eight that is not clean will not be
    "  vpcmpgtd ymm14, ymm1, ymm5",
    "  vpandn ymm13, ymm9, ymm13",
    "  vpandn ymm14, ymm7, ymm14",
    "  vpor ymm13, ymm13, ymm14",
    "  vpsrld ymm13, ymm13, 5",
    "  vpandn ymm13, ymm13, ymmword ptr [rip + .Lpb_bit6]",
    "  vpaddb ymm10, ymm10, ymm13",
    "  vpor ymm10, ymm10, ymm12",
    "  vpmovmskb r14d, ymm10",
    ".if \\cut",
    "  mov ecx, 256",
    "  sub ecx, r15d",
    "  shr ecx, 3",
    "  bzhi r14d, r14d, ecx",
    ".endif",
    "  and r14d, 0x11111111",
    "  jz .Lpb_next",
    "  LKE_PB_G ymm0, r9 + ymm6*8 + 16", // the Pi, its domain
    "  LKE_PB_G ymm3, r9 + ymm0*8 + 8",
    "  vpmulld ymm4, ymm3, ymmword ptr [rip + .Lpb_x]", // `place`
    "  vpmulld ymm5, ymm8, ymmword ptr [rip + .Lpb_y]",
    "  vpaddd ymm4, ymm4, ymm5",
    "  vpsrld ymm4, ymm4, 27 - {CB}",
    "  vpor ymm4, ymm4, ymmword ptr [rip + .Lpb_low5]",
    "  LKE_PB_G ymm5, ymm4 + {CACHE} + 128 - 31",
    "  LKE_PB_G ymm6, ymm4 + {CACHE} + 128 - 27",
    "  vpcmpeqd ymm5, ymm5, ymm8",
    "  vpcmpeqd ymm6, ymm6, ymm3",
    "  vpand ymm5, ymm5, ymm6",
    "  vpand ymm4, ymm4, ymm5",
    "  vmovdqa ymmword ptr [rip + .Lpb_found], ymm4",
    "  vpor ymm10, ymm10, ymmword ptr [rip + .Lpb_kinds]",
    "  vpcmpeqd ymm5, ymm10, ymmword ptr [rip + .Lpb_plain_question]",
    "  vblendvps ymm4, ymm10, ymm4, ymm5",
    "  vmovdqa ymmword ptr [rip + .Lpb_go_to], ymm4",
    ".endm",
    // the next lane of these eight that has something to do, or the next eight
    ".macro LKE_PB_GO",
    "  tzcnt ecx, r14d",
    "  blsr r14d, r14d",
    "  jc .Lpb_next",
    "  movsxd rax, dword ptr [.Lpb_go_to + rcx]",
    "  lea rbx, [r15 + rcx*8 - 256]",
    "  mov edx, dword ptr [{CACHE} + 128 - 31 + rax + 16]",
    "  jmp qword ptr [{CACHE} + 128 - 31 + rax + 8]",
    ".endm",
    // a stop at the node rbx: the reason goes to the caller, or \\by does what is to do for the kernel
    ".macro LKE_PB_STOP why, by",
    "  mov rdi, qword ptr [rsp]",
    "  mov eax, \\why",
    "  test rdi, rdi",
    "  jz .Lpb_leave",
    "  lea rsi, [rbp + rbx]",
    "  vzeroupper",
    "  call \\by",
    "  movabs r9, {NODES}",
    "  vmovdqa ymm15, ymmword ptr [rip + .Lpb_sig]",
    ".endm",
    ".pushsection .text.lke_pair_run,\"ax\",@progbits",
    ".globl lke_pair_block",
    ".type lke_pair_block, @function",
    ".balign 32",
    "lke_pair_block:",
    "  push rbx",
    "  push rbp",
    "  push r12",
    "  push r13",
    "  push r14",
    "  push r15",
    "  push rdx", // the stack is aligned here
    "  mov rbp, rdi",
    "  movabs r9, {NODES}",
    "  movabs r12, {STAMPS}",
    "  movabs r13, {WIN}",
    "  vmovdqa ymm15, ymmword ptr [rip + .Lpb_sig]",
    ".Lpb_from:", // a new front: the one at hand does not know what has moved since
    "  mov r15, rsi",
    "  mov dword ptr [{FRONT}], 0",
    "  test rsi, rsi",
    "  jz .Lpb_end",
    "  add rsi, rbp",
    "  sub rsi, r9",
    "  shr rsi, 3",
    "  sub esi, 32",
    "  mov dword ptr [{FRONT} + 4], esi",
    "  jmp .Lpb_next",
    ".balign 32",
    ".Lpb_no:", // F_CLEAN stands there if both parts have it (`.Lpb_may`)
    "  and dword ptr [rbp + rbx + 28], ~({F_CLEAN} << 8)",
    "  jmp .Lpb_go",
    ".Lpb_yes:",
    "  or dword ptr [rbp + rbx + 28], {F_ARG} << 8",
    ".Lpb_go:",
    "  LKE_PB_GO",
    ".Lpb_next:",
    "  add r15, 256",
    "  jg .Lpb_tail",
    "  LKE_PB_FRONT 0",
    "  LKE_PB_GO",
    ".Lpb_tail:",
    "  cmp r15d, 256",
    "  jge .Lpb_end",
    "  LKE_PB_FRONT 1",
    "  LKE_PB_GO",
    ".Lpb_may:", // a question of a node whose parts may both be clean: F_CLEAN goes there before the answer
    "  mov eax, dword ptr [.Lpb_found + rcx]",
    ".Lpb_may_at:",
    "  mov edi, dword ptr [rbp + rbx + 8]",
    "  mov esi, dword ptr [rbp + rbx + 12]",
    "  mov r11d, dword ptr [r9 + rdi*8 + 28]",
    "  and r11d, dword ptr [r9 + rsi*8 + 28]",
    "  and r11d, {F_CLEAN} << 8",
    "  or dword ptr [rbp + rbx + 28], r11d",
    "  mov edx, dword ptr [{CACHE} + 128 - 31 + rax + 16]",
    "  jmp qword ptr [{CACHE} + 128 - 31 + rax + 8]",
    ".Lpb_binder:", // it is clean only if both parts are; is its type a sort?
    "  mov esi, dword ptr [rbp + rbx + 12]",
    "  test byte ptr [r9 + rsi*8 + 29], {F_CLEAN}",
    "  jz .Lpb_go",
    "  mov esi, dword ptr [rbp + rbx + 8]",
    "  test byte ptr [r9 + rsi*8 + 29], {F_CLEAN}",
    "  jz .Lpb_go",
    ".Lpb_plain:",
    "  LKE_PB_STOP {OTHER}, {BY_PLAIN}",
    ".Lpb_done:",
    "  cmp dword ptr [{FRONT}], 0",
    "  je .Lpb_go",
    "  lea rsi, [rbx + 32]",
    "  jmp .Lpb_from",
    ".Lpb_miss:", // F_CLEAN stands there for the case that the answer is yes: it goes at each stop
    "  and dword ptr [rbp + rbx + 28], ~({F_CLEAN} << 8)",
    "  LKE_PB_STOP {MISS}, {BY_MISS}",
    "  cmp rax, 1",
    "  jb .Lpb_go",
    "  je .Lpb_replay",
    // The mask in r14d has one bit per pending lane. Only a hit in the
    // replaced slot needs replay. Restore provisional F_CLEAN at may_at.
    "  vmovd xmm1, eax",
    "  vpbroadcastd ymm1, xmm1",
    "  vpcmpeqd ymm1, ymm1, ymmword ptr [rip + .Lpb_found]",
    "  vpmovmskb edx, ymm1",
    "  test edx, r14d",
    "  jz .Lpb_may_at",
    ".Lpb_replay:",
    "  mov rsi, rbx", // its program is there: the node is met again
    "  jmp .Lpb_from",
    ".Lpb_rest:",
    "  mov edx, {REST}",
    ".Lpb_both_ways:",
    "  and dword ptr [rbp + rbx + 28], ~({F_CLEAN} << 8)",
    "  LKE_PB_STOP edx, {BY_REST}",
    "  jmp .Lpb_done",
    ".Lpb_left:",
    "  mov edx, {LIFTS}",
    "  jmp .Lpb_both_ways",
    ".Lpb_leave:",
    "  vzeroupper",
    "  add rax, rbx",
    "  pop rdx",
    "  pop r15",
    "  pop r14",
    "  pop r13",
    "  pop r12",
    "  pop rbp",
    "  pop rbx",
    "  ret",
    ".Lpb_end:",
    "  xor eax, eax",
    "  jmp .Lpb_leave",
    ".irp n, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24",
    "  LKE_PB_VISITS \\n",
    ".endr",
    ".Lpb_more:", // more layers: r8 where the next one says what it reads, r10 its cells
    "  LKE_PB_FIRST",
    "  movzx ecx, byte ptr [rdx + 32]",
    "  lea eax, [rcx*8]",
    "  mov r8, rdx",
    "  sub r8, rax",
    "  lea r10, [r13 + 32]",
    "2:",
    "  LKE_PB_LAYER r8, r10",
    "  add r8, 8",
    "  add r10, 32",
    "  dec ecx",
    "  jnz 2b",
    "  jmp qword ptr [rdx]",
    ".irp o, 0,1",
    ".irp c, 0,1,2,3",
    ".irp k, 0,1,2,3",
    ".irp s, 0,1,2,3",
    "  LKE_PB_TERMS \\s, \\k, \\c, \\o",
    ".endr",
    ".endr",
    ".endr",
    ".endr",
    ".Lpb_terms:", // more blocks of terms
    "  vpxor xmm6, xmm6, xmm6",
    "  lea r8, [rdx + {DATA}]",
    "  LKE_PB_LOOP LKE_PB_S, 33, 48",
    "  LKE_PB_LOOP LKE_PB_K, 34, 48",
    "  LKE_PB_LOOP LKE_PB_C, 35, 64",
    "  LKE_PB_LOOP LKE_PB_O, 36, 64",
    "  vptest ymm6, ymm6",
    "  jnz .Lpb_no",
    "  jmp qword ptr [rdx + 8]",
    ".irp n, 1,2,3,4",
    "  LKE_PB_LEVELS \\n",
    ".endr",
    ".Lpb_levels:", // level operations, or more blocks of levels
    "  LKE_PB_HEADS",
    "  movzx r10d, byte ptr [rdx + 37]",
    "  test r10d, r10d",
    "  jz 5f",
    "4:", // the result of one from its table, see `level_op`; when it is not there `rest` makes all of them
    "  movzx eax, word ptr [r8]",
    "  mov eax, dword ptr [r13 + rax*4]",
    "  add eax, dword ptr [r8 + 4]",
    "  mov eax, dword ptr [r13 + rax*4]",
    "  xor eax, dword ptr [r8 + 12]",
    "  movzx ecx, word ptr [r8 + 2]",
    "  mov ecx, dword ptr [r13 + rcx*4]",
    "  add ecx, dword ptr [r8 + 8]",
    "  mov ecx, dword ptr [r13 + rcx*4]",
    "  xor ecx, dword ptr [r8 + 16]",
    "  mov r11d, eax",
    "  shl rax, 32",
    "  or rax, rcx",
    "  crc32 r11, rax", // `op_place`
    "  and r11d, {OPS_MASK} << 4",
    "  cmp rax, qword ptr [{OPS} + r11]",
    "  jne .Lpb_rest",
    "  mov eax, dword ptr [{OPS} + r11 + 8]",
    "  mov ecx, dword ptr [r8 + 20]",
    "  mov dword ptr [r13 + rcx*4], eax",
    "  add r8, 24",
    "  dec r10d",
    "  jnz 4b",
    "5:",
    "  movzx ecx, byte ptr [rdx + 38]",
    "  test ecx, ecx",
    "  jz 7f",
    "6:",
    "  LKE_PB_V r8",
    "  add r8, 144",
    "  dec ecx",
    "  jnz 6b",
    "7:",
    "  jmp qword ptr [rdx + 16]",
    ".Lpb_lifts:", // lifted terms that were found equal before, see `lifted`
    "  mov r8d, dword ptr [rdx + 28]",
    "  movzx r10d, word ptr [rdx + 40]",
    "2:",
    "  movzx eax, word ptr [r8]",
    "  mov eax, dword ptr [r13 + rax*4]",
    "  movzx ecx, word ptr [r8 + 2]",
    "  mov ecx, dword ptr [r13 + rcx*4]",
    "  cmp word ptr [r9 + rcx*8 + 26], 0",
    "  je 4f",
    "  shl rax, 32",
    "  or rax, rcx",
    "  mov ecx, dword ptr [r8 + 4]",
    "  mov r11d, ecx",
    "  crc32 r11, rax",
    "  and r11d, {LIFT_MASK}",
    "  shl r11d, 4",
    "  cmp rax, qword ptr [{LIFT} + r11]",
    "  jne .Lpb_left",
    "  cmp rcx, qword ptr [{LIFT} + r11 + 8]",
    "  jne .Lpb_left",
    "3:",
    "  add r8, 8",
    "  dec r10d",
    "  jnz 2b",
    "  jmp .Lpb_yes",
    "4:", // nothing loose: the very node
    "  cmp eax, ecx",
    "  je 3b",
    "  jmp .Lpb_no",
    ".irp x, 0,1,2,3,4",
    ".irp f, 0,1,2,3,4",
    "  LKE_PB_SMALL \\f, \\x, 0",
    "  LKE_PB_SMALL \\f, \\x, 1",
    ".endr",
    ".endr",
    ".size lke_pair_block, . - lke_pair_block",
    ".popsection",
    ".pushsection .rodata.lke_pair_run,\"a\",@progbits",
    ".balign 32",
    ".Lpb_sig:",
    ".rept 8",
    ".long {SIG}",
    ".endr",
    ".Lpb_nargs:",
    ".rept 8",
    ".long {SIG_N}",
    ".endr",
    ".Lpb_full:",
    ".rept 8",
    ".long {SIG_FULL}",
    ".endr",
    ".Lpb_zero:",
    ".rept 8",
    ".long 0",
    ".endr",
    // What a node is, by its tag: 0 an application, 0x5f a binder, 0xaf all others. The front adds 0x40 if both parts may be
    // clean. Bit 7: there is something to do; bits 4 and 5: a binder, plain code
    ".Lpb_own:",
    ".rept 2",
    ".byte 0x0f, 0xaf, 0xaf, 0xaf, 0, 0x5f, 0x5f, 0xaf, 0xaf, 0xaf, 0xaf, 0xaf, 0x0f, 0x0f, 0x0f, 0x0f",
    ".endr",
    // what the argument is: 0x40 a tag with F_TD, to which 0x40 comes if both types are known; 0xa0 plain code. 15: of no
    // application
    ".Lpb_arg:",
    ".rept 2",
    ".byte 0, 0x40, 0xa0, 0x40, 0x40, 0x40, 0x40, 0, 0, 0xa0, 0xa0, 0xa0, 0, 0, 0, 0",
    ".endr",
    ".Lpb_records:",
    ".long 0, 32, 64, 96, 128, 160, 192, 224",
    ".irp w, 0x40, 31, {KEY_X}, {KEY_Y}, 0xffffff8f",
    ".if \\w == 0x40",
    ".Lpb_bit6:",
    ".elseif \\w == 31",
    ".Lpb_low5:",
    ".elseif \\w == {KEY_X}",
    ".Lpb_x:",
    ".elseif \\w == {KEY_Y}",
    ".Lpb_y:",
    ".else",
    ".Lpb_kinds:",
    ".Lpb_plain_question:",
    ".endif",
    ".rept 8",
    ".long \\w",
    ".endr",
    ".endr",
    ".globl lke_pair_visits",
    "lke_pair_visits:",
    ".irp n, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24",
    ".quad .Lpb_v\\n",
    ".endr",
    ".quad .Lpb_more",
    ".globl lke_pair_terms",
    "lke_pair_terms:",
    ".irp s, 0,1,2,3",
    ".irp k, 0,1,2,3",
    ".irp c, 0,1,2,3",
    ".irp o, 0,1",
    ".quad .Lpb_t\\s\\()\\k\\()\\c\\()\\o",
    ".endr",
    ".endr",
    ".endr",
    ".endr",
    ".globl lke_pair_levels",
    "lke_pair_levels:",
    ".quad .Lpb_levels, .Lpb_l1, .Lpb_l2, .Lpb_l3, .Lpb_l4",
    ".globl lke_pair_small",
    "lke_pair_small:",
    ".irp lv, 0,1",
    ".irp f, 0,1,2,3,4",
    ".irp x, 0,1,2,3,4",
    ".quad .Lpb_s\\lv\\()\\f\\()\\x",
    ".endr",
    ".endr",
    ".endr",
    ".globl lke_pair_ways",
    "lke_pair_ways:",
    ".quad .Lpb_yes, .Lpb_lifts, .Lpb_terms, .Lpb_no",
    ".quad .Lpb_miss, .Lpb_may, .Lpb_binder, .Lpb_plain",
    ".popsection",
    // what the front says of the eight nodes at hand: where they go; the entry found for a question, or 0
    ".pushsection .bss.lke_pair_run,\"aw\",@nobits",
    ".balign 32",
    ".Lpb_go_to:",
    ".zero 32",
    ".Lpb_found:",
    ".zero 32",
    ".popsection",
    HEADS = sym HEADS, CACHE = sym CACHE, OPS = sym OPS, LIFT = sym LIFT,
    NODES = const NODES_AT, STAMPS = const STAMPS_AT, WIN = const WIN_AT, C_HEAD = const C_HEAD,
    SIG = const SIG, SIG_N = const SIG_N, SIG_FULL = const SIG_FULL, DATA = const std::mem::size_of::<Prog>(),
    CB = const CB, OPS_MASK = const (1u32 << OPB) - 1, KEY_X = const KEY_X as i32, KEY_Y = const KEY_Y as i32,
    LIFT_MASK = const (1u32 << LIFTB) - 1,
    F_CLEAN = const F_CLEAN as u32, F_ARG = const F_ARG as u32,
    OTHER = const OTHER, LIFTS = const LIFTS, MISS = const MISS, REST = const REST,
    FRONT = sym FRONT, BY_PLAIN = sym super::plain, BY_MISS = sym super::miss, BY_REST = sym super::settled,
);
/// The addresses the code has in it.
const NODES_AT: usize = BASE;
use std::mem::{offset_of, size_of};
const _: () = {
    // the places of the fields the code reads
    assert!(offset_of!(Rec, a) == 8 && offset_of!(Rec, b) == 12 && offset_of!(Rec, c) == 16);
    assert!(offset_of!(Rec, head) == 20 && offset_of!(Rec, range) == 26 && offset_of!(Rec, tag) == 28);
    assert!(offset_of!(Rec, flags) == 29 && offset_of!(Rec, nargs) == 30 && PI == LAM + 1);
    assert!(NU == 4 && size_of::<Rec>() == 32 && size_of::<Head>() == 128);
    assert!(offset_of!(Ent, key) == 0 && offset_of!(Ent, run) == 8 && offset_of!(Ent, off) == 16);
    assert!(size_of::<Ent>() == 32);
    assert!(offset_of!(Cache, e) == 128 && offset_of!(Front, moved) == 0 && offset_of!(Front, id) == 4);
    assert!(F_CLEAN == 8 && F_TD == 64 && APP == 4 && LAM == 5 && NAT == 9 && BVAR == 1 && SORT == 2 && CONST == 3);
    assert!(PI == 6 && LET == 7 && PROJ == 8 && STR == 10 && BYTES == 11);
    assert!(offset_of!(LOp, key) == 0 && offset_of!(LOp, r) == 8 && size_of::<LOp>() == 16);
    assert!(offset_of!(Prog, terms) == 0 && offset_of!(Prog, then) == 8 && offset_of!(Prog, after) == 16);
    assert!(offset_of!(Prog, levels) == 24 && offset_of!(Prog, lifts) == 28 && offset_of!(Prog, layers) == 32);
    assert!(offset_of!(Prog, s) == 33 && offset_of!(Prog, k) == 34 && offset_of!(Prog, c) == 35);
    assert!(offset_of!(Prog, o) == 36 && offset_of!(Prog, ops) == 37 && offset_of!(Prog, lv) == 38);
    assert!(offset_of!(Prog, nlifts) == 40 && size_of::<Prog>() == 48);
    assert!(offset_of!(Consts, is) == 16 && size_of::<Consts>() == 48);
    assert!(offset_of!(Pairs, r) == 16 && offset_of!(Pairs, is) == 32 && size_of::<Pairs>() == 64);
    assert!(offset_of!(LevelOp, ox) == 4 && offset_of!(LevelOp, oy) == 8 && offset_of!(LevelOp, cx) == 12);
    assert!(offset_of!(LevelOp, cy) == 16 && offset_of!(LevelOp, to) == 20 && size_of::<LevelOp>() == 24);
    assert!(offset_of!(Levels8, ol) == 16 && offset_of!(Levels8, r) == 48 && offset_of!(Levels8, or) == 80);
    assert!(offset_of!(Levels8, is) == 112 && size_of::<Levels8>() == 144);
    assert!(offset_of!(Lifted, v) == 2 && offset_of!(Lifted, by) == 4 && size_of::<Lifted>() == 8);
    assert!(offset_of!(Small, x) == 16 && offset_of!(Small, is) == 32 && offset_of!(Small, lf) == 48);
    assert!(offset_of!(Small, lx) == 56 && offset_of!(Small, lis) == 64);
};
/// Called once at the start: the address of the stamps is made by `heap.rs`, a constant expression cannot compare it.
pub fn same_places() -> bool {
    STAMPS as usize == STAMPS_AT && NODES as usize == NODES_AT && WIN as usize == WIN_AT
}
