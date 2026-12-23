//! The slow side: weak head forms, types and equality of closures. The rules are those of the kernel's type theory;
//! what makes a shortcut right stands at the shortcut. The parts:
//!   engine.rs       the state, the five functions the other modules call, limits, what is known of the prelude
//!   engine_inst.rs  closures to nodes: instantiation, beta, the cells of variables
//!   engine_head.rs  the head machine: weak head forms, recursors, literals, native arithmetic
//!   engine_type.rs  types of nodes and closures, proofs, unit-like types
//!   engine_conv.rs  equality of nodes
//!   engine_walk.rs  equality of closures: nothing is built before two heads differ
//!
//! For all of them: closures have k = 0 and are read in the present context (`self.cl`); terms are well typed (their
//! check is done or owed by the caller). `Err(Stop::Decline)` is a limit: it is never turned into an answer (condition
//! 43).
//!
//! Two flags inside. `over`: a budget of steps is used up; every function then returns at once with something
//! meaningless, nobody writes a memo, and only the probe that set the budget may clear the flag. `dead`: anything else
//! that ends the work (a term that is not well typed, a construct nobody knows); it is never cleared before the answer
//! of the front, which is then exit 2.
use crate::clo::*;
use crate::heap::*;
use crate::info::*;
use crate::kernel::*;
use crate::prelude::Op;

/// A term of the head machine: node n under the nodes pool[off .. off + len] and the substitution ls of its levels.
#[derive(Clone, Copy, Default)]
#[repr(C, align(16))]
pub struct Clo {
    pub n: u32,
    pub off: u32,
    pub len: u32,
    pub ls: u32,
}
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct IMemo {
    pub n: u32,
    pub dls: u32,
    pub e: [u32; 4],
    pub r: u32,
    pub kind: u32, // 0 instantiation, 1 abstraction
}
/// The constants the engine makes itself and the names of the operations. A name is NO_NAME, a node 0, as long as the
/// prelude has not verified it: then nothing in a file can match it. Nodes: made again when the engine's nodes are
/// dropped.
#[derive(Clone, Copy, Default)]
pub struct Known {
    pub nat: u32,
    pub zero: u32,
    pub succ: u32,
    pub tru: u32,
    pub fals: u32,
    pub string: u32,
    pub bytes: u32,
    pub nat_name: u32,
    pub zero_name: u32,
    pub succ_name: u32,
    pub add_name: u32,
    pub sub_name: u32,
}
pub const NO_NAME: u32 = u32::MAX;
pub const O_SUCC: u8 = Op::Succ as u8 + 1;
pub const O_ADD: u8 = Op::Add as u8 + 1;
pub const O_SUB: u8 = Op::Sub as u8 + 1;
pub const O_MUL: u8 = Op::Mul as u8 + 1;
pub const O_DIV: u8 = Op::Div as u8 + 1;
pub const O_MOD: u8 = Op::Mod as u8 + 1;
pub const O_GCD: u8 = Op::Gcd as u8 + 1;
pub const O_BEQ: u8 = Op::Beq as u8 + 1;
pub const O_BLE: u8 = Op::Ble as u8 + 1;
pub const O_LAND: u8 = Op::Land as u8 + 1;
pub const O_LOR: u8 = Op::Lor as u8 + 1;
pub const O_XOR: u8 = Op::Xor as u8 + 1;
pub const O_SHL: u8 = Op::ShiftLeft as u8 + 1;
pub const O_SHR: u8 = Op::ShiftRight as u8 + 1;
pub const O_POW: u8 = Op::Pow as u8 + 1;
pub const O_SIZE: u8 = Op::BytesSize as u8 + 1;
pub const O_GET: u8 = Op::BytesGet as u8 + 1;

/// The build `--cfg tiny` has tables so small that the small tests fill and empty them all the time.
const fn bits(b: u32, tiny: u32) -> u32 {
    if cfg!(tiny) {
        tiny
    } else {
        b
    }
}
pub const IMB: u32 = bits(20, 4); // instantiations remembered
pub const CMB: u32 = bits(20, 4); // nodes built in the context itself
pub const NCB: usize = 1 << bits(16, 3); // constants and sorts with their levels put in
pub const KPMAX: usize = 1 << bits(24, 11);
pub const POOL: usize = 1 << 26;
pub const PMAX: u32 = (1 << 26) - (1 << 20); // the pool's top may not be over this when something recurses
/// Steps one question may take.
const QUESTION: u64 = 2_000_000_000;

pub struct Eng {
    /// nodes: pool[i] for i < DEPTH is the node of context variable i if cid[i] is its cell; above it a stack
    pub pool: Vec<u32>,
    pub cid: Vec<u32>,
    pub ptop: u32,
    pub stk: Vec<Clo>,
    pub sp: usize,
    pub th: Vec<Clo>, // arguments the machine has not built yet
    pub im: Vec<IMemo>,
    pub cm: Vec<[u32; 4]>, // nodes built in the context: node, cell of its lowest variable, binders passed, result
    pub kp: Vec<u32>,
    pub nc: Vec<[u32; 3]>,
    pub cc: Vec<[u32; 3]>,  // constant node, substitution -> substitution of its own parameters
    pub neg: Vec<u64>,      // pairs of nodes that are different
    pub fp: Vec<[u32; 2]>,  // pairs of nodes whose arguments were compared in vain
    pub sc: Vec<[u32; 3]>,  // one unfolding
    pub cwm: Vec<[u32; 8]>, // pairs of closures found equal in this question
    pub pairs: Vec<(Cl, Cl)>,
    pub locs: Vec<(Cl, u32)>, // binders passed by the comparison: domain, cell or 0; the first `ln` are open
    pub ln: usize,
    pub lf: usize,          // where the binders of this comparison begin
    pub lbase: u32,         // serial of its first cell
    pub ser: Vec<[u32; 3]>, // by cell id: `e_serial`; it names nodes of the file only, so it lives for the whole run
    /// `e_serial_slow`: cells that wait for a number; empty between calls
    pub ser_todo: Vec<u32>,
    pub locid: u32,
    pub nextloc: u32,
    pub check: u32,
    pub cw0: u64,
    pub own: u32, // slots from here on were made by this question; those before it belong to who asked
    pub cw: u64,
    pub steps: u64,
    pub limit: u64,
    pub over: bool,
    pub dead: &'static str,
    pub floor: u32,
    pub want: u32,
    pub got: bool,
    pub wclo: bool, // the wanted field is given back as the closure it is, in `fclo`
    pub fclo: Clo,
    // nodes that stood for the whole machine on its way: they have the weak head form of the node it runs on
    pub met: Vec<u32>,
    pub last_rule: u32,
    pub unit: IdMap<u32, bool>,
    pub zk: Vec<u8>, // by level: 0 unknown, 1 zero, 2 never zero, 3 depends
    pub k: Known,
    sig: u64,
    pub sp_min: usize, // the machine's stack must stay above this address
    /// the plain rules are asked as the judge: they must not call the engine
    pub judge: bool,
    /// audit build: `LKE_AUDIT_PART=i/n` audits every n-th declaration only, so that n runs share the work; questions
    /// asked and answered
    #[cfg(audit)]
    pub part: (u32, u32, u64, u64),
    #[cfg(audit)]
    pub ask: crate::engine_audit::Ask,
    /// steps of the judge for one question of the file: `LKE_JUDGE=n`, 300,000 when nothing is said
    #[cfg(audit)]
    judge_steps: u64,
}
#[cfg(audit)]
fn audit_part() -> (u32, u32, u64, u64) {
    let Ok(v) = std::env::var("LKE_AUDIT_PART") else { return (0, 1, 0, 0) };
    let mut it = v.split('/').map(|x| x.parse::<u32>().expect("LKE_AUDIT_PART=i/n"));
    let (i, n) = (it.next().unwrap(), it.next().expect("LKE_AUDIT_PART=i/n"));
    assert!(i < n);
    (i, n, 0, 0)
}
fn zeroed<T: Copy>(n: usize) -> Vec<T> {
    // zero is a valid value of every T used here; the pages are backed when touched
    unsafe {
        let l = std::alloc::Layout::array::<T>(n).unwrap();
        let p = std::alloc::alloc_zeroed(l) as *mut T;
        if p.is_null() {
            limit("out of memory")
        }
        Vec::from_raw_parts(p, n, n)
    }
}
#[cfg(not(tiny))]
fn pool() -> Vec<u32> {
    zeroed(POOL)
}
/// Nothing lies under the pool in the tiny build: who reads eight entries where the context has fewer ends there
/// (condition 2 of `engine_loop.rs`).
#[cfg(tiny)]
fn pool() -> Vec<u32> {
    const AT: usize = 0x3300_0000_0000;
    crate::heap::map_fixed(AT, POOL * 4);
    unsafe { Vec::from_raw_parts(AT as *mut u32, POOL, POOL) }
}
impl Eng {
    pub fn new() -> Eng {
        let mut cm = zeroed::<[u32; 4]>(1 << CMB);
        crate::engine_loop::loop_setup(cm.as_mut_ptr());
        Eng {
            pool: pool(),
            cid: zeroed(DEPTH + 1),
            ptop: DEPTH as u32,
            stk: zeroed(1 << 24),
            sp: 0,
            th: Vec::with_capacity(1 << 12),
            im: zeroed(1 << IMB),
            cm,
            kp: Vec::with_capacity(KPMAX),
            nc: zeroed(NCB),
            cc: zeroed(NCB),
            neg: zeroed(1 << 20),
            fp: zeroed(1 << 18),
            sc: zeroed(1 << 18),
            cwm: zeroed(1 << 14),
            pairs: Vec::with_capacity(1 << 12),
            locs: vec![],
            ln: 0,
            lf: 0,
            lbase: 0,
            ser: vec![],
            ser_todo: vec![],
            locid: 0,
            nextloc: 1,
            check: 0,
            cw0: 0,
            own: 0,
            cw: 0,
            steps: 0,
            limit: u64::MAX,
            over: false,
            dead: "",
            floor: u32::MAX,
            want: u32::MAX,
            got: false,
            wclo: false,
            fclo: Clo { n: 0, off: 0, len: 0, ls: 0 },
            met: vec![],
            last_rule: 0,
            unit: Default::default(),
            zk: vec![],
            k: Known::default(),
            sig: 0,
            sp_min: 0,
            judge: false,
            #[cfg(audit)]
            part: audit_part(),
            #[cfg(audit)]
            ask: Default::default(),
            #[cfg(audit)]
            judge_steps: std::env::var("LKE_JUDGE").map_or(300_000, |n| n.parse().expect("LKE_JUDGE=n")),
        }
    }
    /// The engine's nodes are gone: everything that names one goes too.
    #[cold]
    #[inline(never)]
    fn forget(&mut self) {
        clear_all(&mut self.cid);
        crate::engine_loop::loop_forget();
        clear_all(&mut self.im);
        clear_all(&mut self.cm);
        self.kp.clear();
        clear_all(&mut self.nc);
        clear_all(&mut self.cc);
        clear_all(&mut self.neg);
        clear_all(&mut self.fp);
        clear_all(&mut self.sc);
        clear_all(&mut self.cwm);
        self.unit.clear();
    }
}
/// The machine's stack pointer.
#[inline(always)]
pub fn sp_now() -> usize {
    let x: usize;
    unsafe { std::arch::asm!("mov {}, rsp", out(reg) x, options(nomem, nostack, preserves_flags)) }
    x
}

impl Kernel {
    // ---------------------------------------------------------------------------------------------- the front
    /// The node a closure stands for: no loose variables; variables of the context are CELL nodes, a `let` variable is
    /// its value.
    pub fn force(&mut self, x: Cl) -> R<u32> {
        self.e_begin();
        let n = self.e_force(x);
        self.e_end()?;
        Ok(n)
    }
    /// The node of the context's variable at position i (the outermost is 0).
    pub fn ctx_node(&mut self, i: u32) -> R<u32> {
        self.e_begin();
        Ok(self.e_cell(i))
    }
    /// Are the two terms equal? Their types may differ.
    pub fn conv(&mut self, x: Cl, y: Cl) -> R<bool> {
        self.e_begin();
        // terms of the plain modules bring variables of their own
        self.en.lbase = self.en.lbase.max(nd(x.n).cell as u32).max(nd(y.n).cell as u32);
        let (s, t) = (self.cl.stop, self.cl.etop);
        let r = self.cw(x, y);
        self.cl.stop = s;
        self.cl.etop = t;
        self.e_end()?;
        if r {
            self.audit_eq("conv", x, y)
        }
        #[cfg(audit)]
        self.ask_wrong(x, y);
        Ok(r)
    }
    /// Weak head normal form, everything unfolded.
    pub fn whnf_clo(&mut self, x: Cl) -> R<Cl> {
        self.e_begin();
        let y = self.e_whnf_clo(x);
        self.e_end()?;
        #[cfg(audit)]
        self.ask_whnf_of(x, y);
        Ok(y)
    }
    /// The type of a well typed term; nothing is checked.
    pub fn type_clo(&mut self, x: Cl) -> R<Cl> {
        self.e_begin();
        let y = self.e_type_clo(x);
        self.e_end()?;
        #[cfg(audit)]
        self.ask_type_of(x, y);
        Ok(y)
    }
    /// The level l such that the well typed term x has type `Sort l`; reject when its type is no sort.
    pub fn sort_clo(&mut self, x: Cl) -> R<LevelId> {
        self.e_begin();
        let t = self.e_type_clo(x);
        let w = if self.en.over { t } else { self.e_whnf_clo(t) };
        self.e_end()?;
        let r = nd(w.n);
        if r.tag != SORT {
            return reject("the type is not a sort");
        }
        let l = self.lv.sub_level(r.a, env(w.e).ls);
        #[cfg(audit)]
        self.ask_sort_of(x, l);
        Ok(l)
    }

    /// Whoever asks the engine for anything it remembers begins here: when its nodes were dropped since, all of that is
    /// forgotten.
    #[inline(always)]
    fn e_era(&mut self) {
        let p = &self.pre;
        let sig = (self.ex.era as u64) << 32
            | (p.ops.len() as u64) << 4
            | (p.nat_ok as u64) << 3
            | (p.string_ok as u64) << 2
            | (p.bytes_ok as u64) << 1
            | p.bool_ok as u64;
        if sig != self.en.sig {
            self.e_known(sig)
        }
    }
    #[inline]
    fn e_begin(&mut self) {
        self.e_era();
        let above = match self.cl.chain.last() {
            Some(&id) => self.e_serial(id)[2],
            None => 0,
        };
        let own = self.cl.stop;
        let e = &mut self.en;
        e.own = own;
        e.lbase = above;
        e.ln = 0;
        e.lf = 0;
        e.ptop = DEPTH as u32;
        crate::engine_loop::loop_begin();
        e.sp = 0;
        e.th.clear();
        e.pairs.clear();
        e.over = false;
        e.dead = "";
        e.floor = u32::MAX;
        e.want = u32::MAX;
        e.wclo = false;
        e.locid = 0;
        e.limit = e.steps + QUESTION;
        #[cfg(audit)]
        if e.ask.on {
            e.limit = e.steps + 1_000_000
        }
        // `cwm` says by these two numbers which question and which binder a pair was met under: neither may come again
        // while it holds one
        e.check = e.check.wrapping_add(1);
        if e.check == 0 {
            clear_all(&mut e.cwm);
            e.check = 1
        }
        e.nextloc = 1;
        e.cw0 = e.cw;
    }
    #[inline(always)]
    fn e_end(&mut self) -> R<()> {
        if self.cl.full {
            return decline("too many closures");
        }
        if self.en.over {
            return decline(if self.en.dead != "" { self.en.dead } else { "too many steps in one comparison" });
        }
        Ok(())
    }
    /// The state of the prelude or the engine's nodes changed.
    #[cold]
    #[inline(never)]
    fn e_known(&mut self, sig: u64) {
        if sig >> 32 != self.en.sig >> 32 {
            self.en.forget()
        }
        self.en.sig = sig;
        crate::engine_loop::loop_ftab(self.ex.ftab);
        self.en.sp_min = self.stack_base - self.max_stack;
        let (nat_ok, bool_ok, string_ok, bytes_ok) =
            (self.pre.nat_ok, self.pre.bool_ok, self.pre.string_ok, self.pre.bytes_ok);
        let mut k = Known {
            nat_name: NO_NAME,
            zero_name: NO_NAME,
            succ_name: NO_NAME,
            add_name: NO_NAME,
            sub_name: NO_NAME,
            ..Known::default()
        };
        if nat_ok {
            (k.nat_name, k.zero_name, k.succ_name) = (self.pre.nat, self.pre.nat_zero, self.pre.nat_succ);
            k.nat = self.mk_const(k.nat_name, 0);
            k.zero = self.mk_const(k.zero_name, 0);
            k.succ = self.mk_const(k.succ_name, 0);
            for (&n, &op) in &self.pre.ops {
                if op == Op::Add {
                    k.add_name = n
                }
                if op == Op::Sub {
                    k.sub_name = n
                }
            }
        }
        if bool_ok {
            k.tru = self.mk_const(self.pre.bool_true, 0);
            k.fals = self.mk_const(self.pre.bool_false, 0);
        }
        if string_ok {
            k.string = self.mk_const(self.pre.string, 0)
        }
        if bytes_ok {
            k.bytes = self.mk_const(self.pre.byte_array, 0)
        }
        self.en.k = k;
    }

    // ---------------------------------------------------------------------------------------------- small things all
    // parts use
    /// One step of work; true: stop.
    #[inline(always)]
    pub(crate) fn e_tick(&mut self) -> bool {
        self.en.steps += 1;
        if self.en.steps > self.en.limit {
            self.en.over = true
        }
        self.en.over
    }
    /// The work cannot go on: exit 2, whatever is around it.
    #[cold]
    #[inline(never)]
    pub(crate) fn e_dead(&mut self, why: &'static str) {
        self.en.over = true;
        if self.en.dead == "" {
            self.en.dead = why
        }
    }
    /// Called at the start of every function that recurses.
    #[inline(always)]
    pub(crate) fn e_deep(&self) {
        if sp_now() < self.en.sp_min || self.en.ptop > PMAX {
            limit("too deep")
        }
        #[cfg(audit)]
        if self.en.ask.on && self.ex.neng > self.en.ask.room {
            limit("a made-up question with too many terms")
        }
    }
    /// 1 zero for all parameters, 2 never zero, 3 it depends.
    #[inline(always)]
    pub(crate) fn e_zk(&mut self, l: u32) -> u8 {
        if let Some(&k) = self.en.zk.get(l as usize) {
            if k != 0 {
                return k;
            }
        }
        self.e_zk_slow(l)
    }
    #[cold]
    #[inline(never)]
    fn e_zk_slow(&mut self, l: u32) -> u8 {
        let k = if self.lv.is_zero(l) {
            1
        } else if self.lv.is_never_zero(l) {
            2
        } else {
            3
        };
        if self.en.zk.len() <= l as usize {
            self.en.zk.resize(l as usize + 64, 0)
        }
        self.en.zk[l as usize] = k;
        k
    }
    #[inline(always)]
    pub(crate) fn e_level_eq(&mut self, a: u32, b: u32) -> bool {
        a == b || self.lv.eq(a, b)
    }
    #[inline(always)]
    pub(crate) fn e_levels_eq(&mut self, a: u32, b: u32) -> bool {
        a == b || self.lv.eq_lists(a, b)
    }
    /// The substitution under which the type, value or rules of the constant node n are read, n itself being read under
    /// ls. The number of levels must be the number of parameters.
    #[inline]
    pub(crate) fn e_const_sub(&mut self, n: u32, i: &Info, ls: u32) -> u32 {
        if i.nup == 0 {
            return 0;
        }
        let r = nd(n);
        let ls = if r.flags & F_LP == 0 { 0 } else { ls };
        let s = (n.wrapping_mul(0x9E3779B1) ^ ls.wrapping_mul(0x85EBCA77)) as usize >> 16 & (NCB - 1);
        let e = self.en.cc[s];
        if e[0] == n && e[1] == ls {
            return e[2];
        }
        let l = self.lv.sub_list(r.b, ls);
        if self.lv.list(l).len() != i.nup as usize {
            limit("a constant with a wrong number of levels")
        }
        let x = self.lv.sub(i.up, l);
        if x >= 1 << 26 {
            limit("too many level substitutions")
        }
        self.en.cc[s] = [n, ls, x];
        x
    }
    #[inline(always)]
    pub(crate) fn e_is_const(&self, n: u32, name: u32) -> bool {
        let r = nd(n);
        r.a == name && r.tag == CONST
    }
    /// A term for messages.
    pub fn show(&self, n: u32, d: u32) -> String {
        let r = nd(n);
        if d == 0 {
            return format!("…{n}");
        }
        match r.tag {
            BVAR => format!("#{}", r.a),
            SORT => format!("Sort{}", r.a),
            CONST => self.nm.show(r.a),
            APP => {
                let (h, args) = self.spine(n);
                let mut s = format!("({}", self.show(h, d));
                for y in args {
                    s.push(' ');
                    s.push_str(&self.show(y, d - 1))
                }
                s + ")"
            }
            LAM => format!("(fun {} => {})", self.show(r.a, d - 1), self.show(r.b, d - 1)),
            PI => format!("(Pi {}, {})", self.show(r.a, d - 1), self.show(r.b, d - 1)),
            LET => format!("(let {} := {}; {})", self.show(r.a, d - 1), self.show(r.b, d - 1), self.show(r.c, d - 1)),
            PROJ => format!("{}.{}", self.show(r.c, d), r.b),
            NAT => {
                if r.c == 0 {
                    format!("{}", r.a as u64 | (r.b as u64) << 32)
                } else {
                    "BIG".into()
                }
            }
            CELL => format!("x{}", r.b),
            _ => format!("lit{}", r.a),
        }
    }

    // ---------------------------------------------------------------------------------------------- the judge
    /// For the audit build (`--cfg audit`): a shortcut said that x and y are equal; the plain rules must say so too.
    #[cfg(audit)]
    pub fn audit_eq(&mut self, who: &str, x: Cl, y: Cl) {
        if self.audit_skip() {
            return;
        }
        // the walk asks between two questions to the engine: its names for the context's variables may be from before
        self.e_era();
        let mut memo = IdMap::default();
        let r = self.plain_force(x, &mut memo).and_then(|a| self.plain_force(y, &mut memo).map(|b| (a, b)));
        match r {
            Ok((a, b)) => self.audit_nodes(who, a, b),
            Err(_) => {
                audit_count::count(if self.en.ask.on { 3 } else { 2 });
                eprintln!("audit: {who}: no term for {x:?} {y:?}")
            }
        }
    }
    /// Whether another run audits this declaration (the nodes read so far say which one it is).
    #[cfg(audit)]
    #[inline(always)]
    pub fn audit_skip(&self) -> bool {
        static mut LAST: (usize, bool) = (usize::MAX, false);
        if self.en.part.1 <= 1 {
            return false;
        }
        let n = self.ex.filed();
        unsafe {
            if LAST.0 != n {
                LAST = (n, ((n as u32).wrapping_mul(0x9E37_79B1) >> 16) % self.en.part.1 != self.en.part.0)
            }
            LAST.1
        }
    }
    /// The same for two nodes without loose variables.
    #[cfg(audit)]
    pub fn audit_nodes(&mut self, who: &str, a: u32, b: u32) {
        if self.audit_skip() {
            return;
        }
        self.en.part.2 += 1;
        audit_count::count(0);
        let d = std::mem::replace(&mut self.depth, (self.cl.chain.len() as u32).max(nd(a).cell.max(nd(b).cell) as u32));
        let (steps, max) = (self.steps, self.max_steps);
        self.max_steps = self.steps + if self.en.ask.on { 300_000 } else { self.en.judge_steps };
        let j = std::mem::replace(&mut self.en.judge, true);
        let r = self.def_eq(a, b);
        self.en.judge = j;
        self.steps = steps;
        self.max_steps = max;
        self.depth = d;
        match r {
            Ok(true) => {
                self.en.part.3 += 1;
                audit_count::count(1);
                if self.en.part.3 % 100_000 == 0 {
                    eprintln!(
                        "audit: not over yet: {} questions, {} agree, node {}",
                        self.en.part.2,
                        self.en.part.3,
                        self.ex.filed()
                    )
                }
            }
            Ok(false) => limit(&format!(
                "AUDIT: {who} said equal, the plain rules say different:\n  {}\n  {}",
                self.show(a, 6),
                self.show(b, 6)
            )),
            Err(_) if self.en.ask.on => audit_count::count(3),
            Err(_) => {
                audit_count::count(2);
                eprintln!("audit: {who}: no answer for {a} {b}")
            }
        }
    }
    /// `force` by the plain substitution. `memo`: the closures of this question that are done; without it a variable's
    /// type would be written and checked once for each time it is named, which has no end in deep contexts.
    #[cfg(audit)]
    pub fn plain_force(&mut self, x: Cl, memo: &mut IdMap<(u32, u32), u32>) -> R<u32> {
        if let Some(&n) = memo.get(&(x.n, x.e)) {
            return Ok(n);
        }
        if x.n == 0 {
            let c = self.cl.cells[self.cl.chain[x.e as usize] as usize];
            if c.val != 0 {
                return self.plain_force(Cl { n: c.val, e: ctx_env(x.e as usize), k: 0 }, memo);
            }
            let t = self.plain_force(Cl { n: c.dom, e: ctx_env(x.e as usize), k: 0 }, memo)?;
            // One variable has one name here too: the engine's node, which an environment may hold already. Its type
            // may be written in another way than plain substitution writes it, so the judge checks what the name rests
            // on: an equal type, and a node of its own.
            let v = self.e_cell(x.e);
            if nd(v).tag != CELL || nd(v).c != 0 {
                limit("AUDIT: a variable of the context is no variable")
            }
            if nd(v).a != t {
                self.audit_nodes("the type of a variable", nd(v).a, t)
            }
            for j in 0..self.cl.chain.len() as u32 {
                if j != x.e && self.cl.cells[self.cl.chain[j as usize] as usize].val == 0 && self.e_cell(j) == v {
                    limit("AUDIT: two variables of one context share a node")
                }
            }
            memo.insert((0, x.e), v);
            return Ok(v);
        }
        let r = nd(x.n);
        let v = *env(x.e);
        if r.range == 0 && (v.ls == 0 || r.flags & F_LP == 0) {
            return Ok(x.n);
        }
        let mut vs = vec![0; v.len as usize];
        for i in 0..v.len {
            let used =
                i < r.extent() && (r.flags & F_WIDE != 0 || i < crate::heap::MASK_BITS && r.mask >> i & 1 != 0);
            vs[(v.len - 1 - i) as usize] = if used {
                let [n, e] = entry(x.e, i);
                self.plain_force(Cl { n, e, k: 0 }, memo)?
            } else {
                self.mk_sort(0)
            };
        }
        let mut n = x.n;
        if v.ls != 0 {
            let (ps, ls) = self.lv.sub_parts(v.ls);
            n = self.inst_levels(n, &ps, ls)
        }
        let n = self.instantiate_rev(n, &vs);
        memo.insert((x.n, x.e), n);
        Ok(n)
    }
    #[cfg(not(audit))]
    #[inline(always)]
    pub fn audit_eq(&mut self, _who: &str, _x: Cl, _y: Cl) {}
    #[cfg(not(audit))]
    #[inline(always)]
    pub fn audit_nodes(&mut self, _who: &str, _a: u32, _b: u32) {}
}

/// The last line of an audit says what was not judged. An audit without that line (a timeout) did not get to the end.
#[cfg(audit)]
pub(crate) mod audit_count {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static N: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    extern "C" {
        fn atexit(f: extern "C" fn()) -> i32;
    }
    extern "C" fn last() {
        let [q, a, n, m] = [0, 1, 2, 3].map(|i| N[i].load(Relaxed));
        eprintln!(
            "audit: over: {q} questions, {a} agree, {n} NOT JUDGED, and {m} inside made-up questions{}",
            if std::env::var_os("LKE_AUDIT_PART").is_some() { " in this part of the declarations" } else { "" }
        );
    }
    /// 0: a question, 1: the judge agrees, 2: no judgement, 3: no judgement in a question of `engine_audit`.
    pub fn count(i: usize) {
        if N[i].fetch_add(1, Relaxed) == 0 && i == 0 {
            unsafe { atexit(last) };
        }
    }
}
