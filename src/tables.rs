//! Where the tables at fixed addresses lie: all of them, in one list, in the order of their addresses. `map_tables` asks
//! the system for them once, at the start, each for itself.
//!
//! **Behind every table lies at least one page that is not mapped, and so before every table.** Whoever goes past an end,
//! up or down, dies there (a signal, never an exit code of ours) instead of reading a word of the neighbour. The list is
//! checked when the program is compiled (`apart_all`): no two tables touch. `map_fixed` takes no place that is in use, and
//! nothing else is put there: what the system places itself lies above 0x7000_0000_0000, and it works down from there.
//!
//! `len` is what a right run may read, not only what it may use: a table by node id that is read before anybody has looked
//! whether the word is an id (`by_id`) is there for all 32 bits; the rest reads as zero.
use crate::clo::*;
use crate::facts::CLASS_AT;
use crate::heap::*;
use crate::info::NAMES_MAX;
use crate::pair::{BELOW, WIN_AT, WIN_BYTES};
use crate::{alike, engine, engine_loop, name, shape};

pub struct Table {
    pub name: &'static str,
    pub at: usize,
    /// bytes; the page in which it ends is there to its end
    pub len: usize,
}
const fn t(name: &'static str, at: usize, len: usize) -> Table {
    Table { name, at, len }
}
pub const TABLES: &[Table] = &[
    // the machine code of the pairs takes a node's number for one with a sign: what is 2^31 or more leads below the first
    // node, where zeroes are (`pair_code::BELOW`; the audit build puts the engine's nodes there itself)
    #[cfg(not(audit))]
    t("nodes", BASE - BELOW, BELOW + by_id::<Rec>(1 << 32)),
    #[cfg(audit)]
    t("nodes", BASE, by_id::<Rec>(1 << 32)),
    t("memos", MEMOS_AT, by_id::<Memo>(1 << 32)),
    t("stamps", STAMPS_AT, by_id::<u32>(E0 as usize)),
    t("lpsets", LPSETS_AT, by_id::<u32>(E0 as usize)),
    t("ftab", FTAB_AT, TAB_BYTES),
    t("etab", ETAB_AT, TAB_BYTES),
    t("atab", ATAB_AT, TAB_BYTES),
    t("seen", SEEN_AT, by_id::<u32>(1 << 32)),
    t("infos", HEAP_END, NAMES_MAX * 64),
    t("pool", engine::POOL_AT, engine::POOL * 4),
    t("slots", SLOTS_AT, SLOTS_MAX * 8),
    t("envs", ENVS_AT, ENVS_MAX * 16),
    // with the word in front of it
    t("chain", CHAIN_AT - 64, 64 + DEPTH * 4),
    // with the word behind it
    t("down", DOWN_AT, DEPTH * 4 + 64),
    t("doms", DOMS_AT, DEPTH * 4),
    // with eight words in front of it
    t("cids", CID_AT - 64, 64 + (DEPTH + 1) * 4),
    t("context-memo", CM_AT, 16 << engine::CMB),
    t("cells", CELLS_AT, CELLS_MAX * 16),
    t("kids", KIDS_AT, CELLS_MAX * 4),
    t("twins", TWINS_AT, CELLS_MAX * 4),
    t("class", CLASS_AT, 2 << 32),
    t("stack", STACK_AT, STACK_BYTES),
    t("side", engine_loop::IMT - 3 * PAGE, 3 * PAGE + engine_loop::IMT_BYTES),
    t("nct", engine_loop::NCT, engine_loop::NCT_BYTES),
    t("wide", engine_loop::WIDE, engine_loop::WIDE_END - engine_loop::WIDE),
    t("doors", engine_loop::DISP, engine_loop::DISP_BYTES),
    t("engine-stack", engine::STK_AT, engine::STK * std::mem::size_of::<engine::Clo>()),
    t("window", WIN_AT, WIN_BYTES),
    t("name-slots", name::TAB_AT, name::TAB_BYTES),
    t("names", name::NAMES_AT, NAMES_MAX * 8),
    t("name-list", name::LIST_AT, name::FILE_NAMES * 4),
    // a text ends below 2^32 and is copied 32 bytes at a time
    t("name-texts", name::TEXT_AT, (1 << 32) + 64),
    t("shapes", shape::SH_AT, shape::SH_LEN),
    t("shape-keys", shape::KEYS_AT, shape::PLACES * 16),
    t("copies-hash", alike::HASH_AT, alike::HASH_LEN),
    t("copies", alike::MET_AT, alike::MET_LEN),
];
/// A static table with a page behind it that `map_tables` closes.
#[repr(C, align(4096))]
pub struct Walled<T>(pub T, pub Page);
#[repr(C, align(4096))]
pub struct Page([u8; PAGE]);
pub const WALL: Page = Page([0; PAGE]);
fn wall() -> usize {
    unsafe { std::ptr::addr_of!(crate::pair::CODE.1) as usize }
}
extern "C" {
    fn mprotect(at: *mut u8, len: usize, prot: i32) -> i32;
}
/// What recursion may use of the stack, and what lies deeper is "too deep", exit 2. How deep a file may be nested is this
/// divided by what a function takes a level, and the compiler decides that (the shipped program has other frames than one
/// built without a profile, and a change of text moves them). Three times R1's 1 GB: what R1 accepted is not "too deep"
/// here as long as no way of recursion takes three times the bytes a level it took there. `--cfg shallow`: so little
/// that small files get there.
pub const RECURSION: usize = if cfg!(shallow) { 1 << 18 } else { 3 << 30 };
/// The checker runs on a stack of its own, mapped like the tables: `RECURSION` (`Kernel::max_stack`), `STACK_REST` for
/// what a function needs that has just asked, `STACK_MORE`, and room for the longest application, whose arguments the
/// loop of instantiation puts on the stack without asking once more (`engine_loop.rs`, 9): 8 bytes each, and an
/// application of n arguments has n nodes, of the file or of the engine.
pub const STACK_AT: usize = 0x3100_0000_0000;
const STACK_BYTES: usize = RECURSION + STACK_REST + STACK_MORE + 8 * ARGS_MAX;
/// What a function needs that has just asked.
const STACK_REST: usize = if cfg!(shallow) { 1 << 18 } else { 64 << 20 };
/// What `deep` keeps free lies behind all the rest, and 1 GB more, because a frame that asks may be some bytes larger: a
/// depth that ended well before `deep` was there ends well now. Addresses alone; a page counts when it is used.
const STACK_MORE: usize = STACK_REST + if cfg!(shallow) { 1 << 17 } else { 1 << 30 };
const ARGS_MAX: usize = if cfg!(shallow) { 1 << 14 } else { F_MAX + E_MAX as usize };
/// A function that calls itself and has no `Kernel::guard` asks here at each turn: exit 2 before the stack is at its end.
/// It asks for the last `STACK_REST` bytes alone, so nobody is refused who has room. On another stack, a test's, it says
/// nothing.
#[inline(always)]
pub fn deep() {
    if crate::engine::sp_now().wrapping_sub(STACK_AT) < STACK_REST {
        limit("too deep")
    }
}
std::arch::global_asm!(
    ".globl lke_on_stack",
    "lke_on_stack:",
    "mov rsp, rsi",
    "xor ebp, ebp",
    "call rdi",
    "ud2"
);
pub fn on_our_stack(f: extern "C" fn() -> !) -> ! {
    extern "C" {
        fn lke_on_stack(f: extern "C" fn() -> !, top: usize) -> !;
    }
    map_fixed(STACK_AT, STACK_BYTES);
    unsafe { lke_on_stack(f, STACK_AT + STACK_BYTES) }
}
pub fn map_tables() {
    for t in TABLES.iter().filter(|t| t.at != STACK_AT) {
        map_fixed(t.at, end(t) - t.at)
    }
    // PROT_NONE
    if unsafe { mprotect(wall() as *mut u8, PAGE, 0) } != 0 {
        limit("cannot close a page")
    }
    #[cfg(past)]
    past()
}
/// `--cfg past`, a planted error: `PAST=name` reads the byte behind the table of this name, `PAST=-name` the one before
/// it, `PAST==name` its first and its last; `PAST=list` says the names. A script beside the tests asks for them all.
#[cfg(past)]
fn past() {
    let Ok(p) = std::env::var("PAST") else { return };
    let read = |at: usize| unsafe { std::ptr::read_volatile(at as *const u8) };
    if p == "code" {
        read(wall());
    }
    for t in TABLES {
        if p == "list" {
            println!("{} {:x} {:x}", t.name, t.at, t.len)
        } else if p == t.name {
            read(end(t));
        } else if p.strip_prefix('-') == Some(t.name) {
            read(t.at - 1);
        } else if p.strip_prefix('=') == Some(t.name) {
            read(t.at);
            read(end(t) - 1);
        }
    }
}
const fn end(t: &Table) -> usize {
    (t.at + t.len + PAGE - 1) / PAGE * PAGE
}
/// Every table begins with a page, and the next one a page or more behind its end.
const fn apart_all(t: &[Table]) -> bool {
    let mut i = 0;
    while i < t.len() {
        if t[i].at % PAGE != 0 || t[i].len == 0 || i + 1 < t.len() && end(&t[i]) + PAGE > t[i + 1].at {
            return false;
        }
        i += 1
    }
    end(&t[t.len() - 1]) < 0x7000_0000_0000
}
const _: () = assert!(apart_all(TABLES));
