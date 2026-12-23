//! A plain, sound checker for Lean 4 exports: exit code 0 accept, 1 reject, 2 decline (a limit or an unknown
//! construct).
#![allow(dead_code)]
mod clo;
mod decl;
mod defeq;
mod engine;
#[cfg(audit)]
mod engine_audit;
mod engine_conv;
mod engine_head;
mod engine_inst;
mod engine_loop;
mod engine_type;
mod engine_walk;
mod env;
mod facts;
mod heap;
mod inductive;
mod infer;
mod info;
mod json;
mod kernel;
mod level;
mod memory;
mod name;
mod nat;
mod native;
mod pair;
mod prelude;
mod read;
mod read_fast;
mod read_line;
mod read_window;
mod reduce;
mod subst;
mod walk;

#[global_allocator]
static MEMORY: memory::Memory = memory::Memory;

fn check(path: &str) -> i32 {
    let open = std::fs::File::open(path).and_then(|f| f.metadata().map(|m| (f, m)));
    let (file, size) = match open {
        Ok((f, m)) if !m.is_dir() => (f, m.len()),
        Ok(_) => {
            eprintln!("cannot read {path}");
            return 2;
        }
        Err(e) => {
            eprintln!("cannot read {path}: {e}");
            return 2;
        }
    };
    let mut k = kernel::Kernel::new(size as usize);
    k.init_prelude();
    let code = match k.check_file(file) {
        Ok(()) => 0,
        // "different" may come from an operation that was not computed (native.rs): no answer
        Err(kernel::Stop::Reject(m)) if k.ex.unknown => {
            eprintln!("decline: a number too long for us was not computed, and then: {m}");
            2
        }
        Err(kernel::Stop::Reject(m)) => {
            eprintln!("reject: {m}");
            1
        }
        Err(kernel::Stop::Decline(m)) => {
            eprintln!("decline: {m}");
            2
        }
    };
    #[cfg(audit)]
    k.pair_report();
    #[cfg(audit)]
    k.en.ask.report();
    std::mem::forget(k); // the process ends now: nobody needs the memory back piece by piece
    code
}

/// What `-C target-cpu=x86-64-v3` lets the compiler use, and optionally ADX (`nat.rs`). Asked of the machine itself:
/// `is_x86_feature_detected!` answers "yes" without looking for whatever the build is allowed to use, so it tests
/// nothing here.
#[inline(never)]
fn machine_has_all() -> bool {
    use std::arch::x86_64::{__cpuid, __cpuid_count};
    let all = |r: u32, bits: &[u32]| bits.iter().all(|&b| r >> b & 1 != 0);
    if __cpuid(0).eax < 7 || __cpuid(0x8000_0000).eax < 0x8000_0001 {
        return false;
    }
    let one = __cpuid(1);
    // SSE3, SSSE3, FMA, CMPXCHG16B, SSE4.1, SSE4.2, MOVBE, POPCNT, OSXSAVE, AVX, F16C
    if !all(one.ecx, &[0, 9, 12, 13, 19, 20, 22, 23, 27, 28, 29]) {
        return false;
    }
    // the system keeps the 256-bit registers
    let kept: u32;
    unsafe { std::arch::asm!("xgetbv", in("ecx") 0, out("eax") kept, out("edx") _, options(nomem, nostack)) }
    // BMI1, AVX2, BMI2, ADX; LZCNT
    let ext = __cpuid_count(7, 0).ebx;
    kept & 6 == 6 && all(ext, &[3, 5, 8]) && (cfg!(no_adx) || all(ext, &[19])) && all(__cpuid(0x8000_0001).ecx, &[5])
}

fn main() {
    // the build uses these instructions everywhere: a machine without them gets "decline", not a crash
    if !machine_has_all() {
        let adx = if cfg!(no_adx) { "" } else { ", ADX" };
        eprintln!("decline: this machine lacks AVX2, BMI2{adx} or another instruction this program is built with");
        std::process::exit(2);
    }
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("usage: checker FILE");
        std::process::exit(2);
    };
    // a panic is a bug of ours, not an answer: it must never look like "accept"
    let t =
        std::thread::Builder::new().stack_size((1 << 30) + (64 << 20)).spawn(move || std::process::exit(check(&path)));
    // the thread ends the process with its answer; it comes back here only by a panic, or when there was no thread
    let _ = t.map(|t| t.join());
    std::process::exit(2);
}
