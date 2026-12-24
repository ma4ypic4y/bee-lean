//! For the test builds: the engine's nodes were dropped; is the number of one left anywhere?
//!
//! Between declarations the engine's nodes go and their numbers are given out again (`Kernel::clear_engine`). A table that
//! still names one would then speak of another term: a wrong yes. Two things stand against that.
//! - What is emptied is taken apart field by field, without `..`, where it is emptied: `Kernel::clear_engine`, `Caches::clear`,
//!   `Clos::clear_engine`, `Exprs::reset`, and `Eng::forget`, which runs when the next question begins. So the compiler asks
//!   about each new field.
//! - Here the tables are read afterwards. Those that stay for the whole run may hold nodes of the file only, or hold the era
//!   beside their nodes. A table at a fixed address needs its line below; a `static` its line in a list
//!   beside the tests, which every merge compares with the text.
use crate::engine::Eng;
use crate::heap::*;
use crate::kernel::Kernel;
use crate::tables::TABLES;

fn left(whose: &str) -> ! {
    limit(&format!("AUDIT: {whose}: a node of the engine is named there though it was dropped"))
}
/// Said by a table that stays: this node is in it.
fn stays(whose: &'static str, n: u32) {
    if n >= E0 && n != NONE {
        left(whose)
    }
}
/// After `Kernel::clear_engine`, where the declaration was accepted.
pub fn from_tables(k: &Kernel) {
    for t in TABLES {
        match t.name {
            // `Exprs::reset` empties them and reads them again
            "nodes" | "memos" | "etab" | "atab" => {}
            // below, and `Clos::clear_engine`
            "cells" | "infos" => {}
            // the engine's own: `from_engine`. The slots of the wide keys stay: no key names one when the memo is empty
            "side" | "nct" | "wide" | "cids" | "context-memo" => {}
            // the chain once more, the other way round (clo.rs): written with it, before it is read
            "down" => {}
            // what lies there belongs to a question or to the context that is open, and is written before it is read
            "stack" | "engine-stack" | "pool" | "slots" | "envs" | "chain" | "doms" => {}
            // numbers of searches, none of which is given out again
            "seen" => {}
            // by node of the file or by cell: flags, sets, places; numbers of nodes of the file
            "stamps" | "lpsets" | "ftab" | "class" | "kids" | "twins" => {}
            // words made from nodes of the file; those of the judge go in `shape::judge::forget`
            "shapes" | "shape-keys" => {}
            // addresses in the program, written once
            "doors" => {}
            // hashes of nodes of the file; nodes of the file and cells (`alike.rs`, condition 8)
            "copies-hash" | "copies" => {}
            // text
            "window" | "name-slots" | "names" | "name-list" | "name-texts" => {}
            other => limit(&format!("AUDIT: the table {other} has no line in gone.rs")),
        }
    }
    if k.cl.cells.iter().any(|c| c.node != 0) {
        left("cells")
    }
    for name in 0..k.nm.len() as u32 {
        let i = crate::info::inf(name);
        for n in [i.ty, i.value, i.body] {
            stays("infos", n)
        }
    }
    let now = k.ex.era;
    if k.inst_memo.iter().any(|(key, _)| key.era == now) {
        left("inst_memo")
    }
    crate::walk::nodes_that_stay(now, &mut stays);
    crate::pair::nodes_that_stay(&mut stays);
}
/// After the first question of an era has emptied the engine (`e_known`).
pub fn from_engine(e: &Eng) {
    fn zero<T>(t: &[T]) -> bool {
        let words = std::mem::size_of_val(t) / 4;
        (0..words).all(|i| unsafe { *(t.as_ptr() as *const u32).add(i) } == 0)
    }
    let whose = [
        ("cid", zero(&e.cid)),
        ("im", zero(&e.im)),
        ("cm", zero(&e.cm)),
        ("nc", zero(&e.nc)),
        ("cc", zero(&e.cc)),
        ("neg", zero(&e.neg)),
        ("fp", zero(&e.fp)),
        ("sc", zero(&e.sc)),
        ("pc", zero(&e.pc)),
        ("cwm", zero(&e.cwm)),
        ("kp", e.kp.is_empty()),
        ("unit", e.unit.is_empty()),
        ("deep", e.deep.is_empty()),
        ("the machine's memos", crate::engine_loop::loop_holds_nothing()),
    ];
    for (name, empty) in whose {
        if !empty {
            left(name)
        }
    }
}
