//! The slow side: weak head forms, types and equality of closures. The rules are those of the kernel's type theory;
//! what makes a shortcut right stands at the shortcut. The parts:
//!   engine.rs       the state, the five functions the other modules call, limits, what is known of the prelude
//!   engine_inst.rs  closures to nodes: instantiation, beta, the cells of variables; the plain way beside the next two
//!   engine_loop.rs  instantiation as one loop, machine code
//!   engine_force.rs a closure written out as a node, machine code
//!   engine_head.rs  the head machine: weak head forms, recursors, literals, native arithmetic
//!   engine_type.rs  types of nodes and closures, proofs, unit-like types
//!   engine_conv.rs  equality of nodes; the plain way beside the next two
//!   engine_same.rs  two spines of one constant, machine code
//!   engine_far.rs   every other pair of nodes, machine code
//!   engine_walk.rs  equality of closures: nothing is built before two heads differ
//!   engine_audit.rs wrong questions, asked in the audit build only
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
impl Clo {
    /// `len` and `ls` in one word, for the question whether both are 0: read through the pointer to the whole.
    #[inline(always)]
    pub unsafe fn len_ls(c: *const Clo) -> u64 {
        const _: () = assert!(std::mem::offset_of!(Clo, len) == 8 && std::mem::offset_of!(Clo, ls) == 12);
        *(c as *const u64).add(1)
    }
}
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct IMemo {
    // Node ids are multiples of NU. Bit 0 marks abstraction only in
    // this cache key, never in the node sent to the engine.
    pub n: u32,
    pub dls: u32,
    pub e: [u32; 4],
    pub r: u32,
}
const _: () = assert!(crate::heap::NU & 1 == 0 && std::mem::size_of::<IMemo>() == 28);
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
pub const IMB: u32 = bits(22, 4); // instantiations remembered
pub const CMB: u32 = bits(23, 4); // nodes built in the context itself
pub const PCB: u32 = bits(19, 3); // core forms of projections
pub const NCB: usize = 1 << bits(19, 3); // constants and sorts with their levels put in
pub const KPMAX: usize = 1 << bits(24, 11);
pub const POOL: usize = 1 << 26;
/// Slots of `neg`, `fp` and `sc`, as powers of two: eight in the tiny build, so that two keys meet at one place there.
pub const NEGB: u32 = if cfg!(tiny) { 3 } else { 20 };
pub const FPB: u32 = if cfg!(tiny) { 3 } else { 18 };
pub const SCB: u32 = if cfg!(tiny) { 3 } else { 18 };
pub const PMAX: u32 = (1 << 26) - (1 << 20); // the pool's top may not be over this when something recurses
/// Steps one question may take.
const QUESTION: u64 = 2_000_000_000;

#[repr(C)]
pub struct Eng {
    /// nodes: pool[i] for i < DEPTH is the node of context variable i if cid[i] is its cell; above it a stack
    pub pool: &'static mut [u32],
    pub cid: &'static mut [u32],
    pub ptop: u32,
    pub stk: &'static mut [Clo],
    pub sp: usize,
    pub th: Vec<Clo>, // arguments the machine has not built yet
    pub im: Vec<IMemo>,
    pub cm: &'static mut [[u32; 4]], // nodes built in the context: node, cell of its lowest variable, binders passed, result
    pub kp: Vec<u32>,
    // instantiations below more binders than a mask has bits (`e_go_deep`), and the words its keys hold; empty when a
    // question begins
    pub deep: std::collections::HashMap<Box<[u32]>, u32>,
    pub deep_words: usize,
    #[cfg(audit)]
    pub deep_era: u32,
    pub nc: Vec<[u32; 3]>,
    pub cc: Vec<[u32; 3]>,  // constant node, substitution -> substitution of its own parameters
    pub neg: Vec<u64>,      // pairs of nodes that are different
    /// where `neg`, `fp` and `sc` lie, for the machine code: they are never moved
    pub neg_at: *mut u64,
    pub fp_at: *mut [u32; 2],
    pub sc_at: *mut [u32; 3],
    pub fp: Vec<[u32; 2]>,  // pairs of nodes whose arguments were compared in vain
    pub sc: Vec<[u32; 3]>,  // one unfolding
    /// structure, its name, field -> core form of the projection; a slot that is taken stays (then the node of the
    /// projection has the memo)
    pub pc: Vec<[u32; 4]>,
    pub cwm: Vec<[u32; 8]>, // pairs of closures found equal in this question
    pub pairs: Vec<(Cl, Cl)>,
    pub locs: Vec<(Cl, u32)>, // binders passed by the comparison: domain, cell or 0; the first `ln` are open
    pub ln: usize,
    pub lf: usize,          // where the binders of this comparison begin
    pub lbase: u32,         // serial of its first cell
    pub ser: Vec<[u32; 3]>, // by cell id: `e_serial`; it names nodes of the file only, so it lives for the whole run
    /// `e_serial_slow`: cells that wait for a number; empty between calls
    pub locid: u32,
    pub nextloc: u32,
    pub check: u32,
    pub cw0: u64,
    pub own: u32, // slots from here on were made by this question; those before it belong to who asked
    /// `e_force_own`: closures of slots before `own` met in this question, and their nodes
    pub owned: u32,
    pub once: IdMap<(u32, u32), u32>,
    pub cw: u64,
    pub steps: u64,
    pub over: bool,
    /// so many comparisons of a recursor's arguments ran dry in this question (`e_rec_budget`, `e_probe_again`)
    pub dry: u32,
    /// `e_probe_again` compares what came out of two recursors, for a few steps
    pub trial: bool,
    /// while a pair is written out for a look (`written_pair`): so many closures more, 16 places of an environment one
    pub write: i64,
    /// `over` was set by a number that Lean's kernel refuses (`e_long`)
    pub hit: bool,
    pub dead: &'static str,
    /// limit - steps, kept exact through every tick: one `sub` and a sign test is a step. `over` is `left < 0`
    /// (e_dead makes it so too). The limit itself is steps + left, worked out only where a probe asks. It stands
    /// apart from `steps` so that the compiler does not fuse the two counters into one vector addition.
    pub left: i64,
    pub floor: u32,
    pub want: u32,
    pub wname: u32,       // the structure's name that belongs to `want`
    pub passed: Vec<u32>, // nodes the machine went on to while it looked for a field: they get what is learned
    pub got: bool,
    pub wclo: bool, // the wanted field is given back as the closure it is, in `fclo`
    pub fclo: Clo,
    // nodes that stood for the whole machine on its way: they have the weak head form of the node it runs on
    pub met: Vec<u32>,
    pub last_rule: u32,
    pub unit: IdMap<u32, bool>,
    pub zk: Vec<u8>, // by level: 0 unknown, 1 zero, 2 never zero, 3 depends
    pub k: Known,
    pub sig: u64,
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
/// The pool and the stack are written at places that only a comparison bounds, so they have their pages in `tables`, with
/// nothing around them: who reads eight entries where the context has fewer ends there, too (condition 2 of
/// `engine_loop.rs`).
/// The pool lies in front of the slots: the machine code reaches it from the chain as the other tables of `clo.rs`.
pub const POOL_AT: usize = crate::info::INFO_END;
pub const STK: usize = 1 << 24;
pub const STK_AT: usize = 0x3300_0000_0000;
/// One of the two; there is one engine in a run.
fn mapped<T: Copy>(at: usize, n: usize) -> &'static mut [T] {
    unsafe { std::slice::from_raw_parts_mut(at as *mut T, n) }
}
impl Eng {
    /// The steps done in this question.
    #[inline(always)]
    pub(crate) fn e_steps(&self) -> u64 {
        self.steps
    }
    pub fn new() -> Eng {
        let cm = mapped::<[u32; 4]>(CM_AT, 1 << CMB);
        crate::engine_loop::loop_setup(cm.as_mut_ptr());
        let (mut neg, mut fp, mut sc) = (zeroed(1 << NEGB), zeroed(1 << FPB), zeroed(1 << SCB));
        Eng {
            pool: mapped(POOL_AT, POOL),
            cid: mapped(CID_AT, DEPTH + 1),
            ptop: DEPTH as u32,
            stk: mapped(STK_AT, STK),
            sp: 0,
            th: Vec::with_capacity(1 << 12),
            im: zeroed(1 << IMB),
            cm,
            kp: Vec::with_capacity(KPMAX),
            deep: Default::default(),
            deep_words: 0,
            #[cfg(audit)]
            deep_era: 0,
            nc: zeroed(NCB),
            cc: zeroed(NCB),
            neg_at: neg.as_mut_ptr(),
            fp_at: fp.as_mut_ptr(),
            neg,
            fp,
            sc_at: sc.as_mut_ptr(),
            sc,
            pc: zeroed(1 << PCB),
            cwm: zeroed(1 << 14),
            pairs: Vec::with_capacity(1 << 12),
            locs: vec![],
            ln: 0,
            lf: 0,
            lbase: 0,
            ser: vec![],
            locid: 0,
            nextloc: 1,
            check: 0,
            cw0: 0,
            own: 0,
            owned: 0,
            once: Default::default(),
            cw: 0,
            steps: 0,
            left: 0,
            over: false,
            dry: 0,
            trial: false,
            write: i64::MAX,
            hit: false,
            dead: "",
            floor: u32::MAX,
            want: u32::MAX,
            wname: 0,
            passed: vec![],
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
    /// The engine's nodes are gone, and the next question begins: everything that names one goes too. The destructuring has
    /// no `..`: a new field must be listed here or the build fails. The test builds read the tables again (gone.rs).
    #[cold]
    #[inline(never)]
    fn forget(&mut self) {
        self.e_deep_forget();
        crate::engine_loop::loop_forget();
        #[rustfmt::skip]
        let Eng {
            cid, im, cm, kp, nc, cc, neg, fp, sc, pc, cwm, unit,
            // emptied by `e_deep_forget`
            deep: _, deep_words: _,
            // addresses: the tables are emptied in place and never moved
            neg_at: _, fp_at: _, sc_at: _,
            // an entry of the context counts only with its cell in `cid`; what lies on a stack belongs to a question
            pool: _, ptop: _, stk: _, sp: _, th: _, pairs: _, locs: _, ln: _, met: _, passed: _,
            // set or emptied when a question begins (`e_begin`), or when it asks for a field
            owned: _, once: _, want: _, wname: _, got: _, wclo: _, fclo: _, last_rule: _,
            // made anew by `e_known`, which calls this
            k: _, sig: _, sp_min: _,
            // cells, slots, levels, counters: no node of the engine
            lf: _, lbase: _, ser: _, locid: _, nextloc: _, check: _, cw0: _, own: _, cw: _, steps: _, left: _,
            over: _, dry: _, trial: _, write: _, hit: _, dead: _, floor: _, zk: _, judge: _,
            // `ask` has the era beside its nodes; the era of `deep` when it is not empty
            #[cfg(audit)]
            deep_era: _,
            #[cfg(audit)]
            part: _,
            #[cfg(audit)]
            ask: _,
            #[cfg(audit)]
            judge_steps: _,
        } = self;
        clear_all(cid);
        clear_all(im);
        clear_all(cm);
        kp.clear();
        clear_all(nc);
        clear_all(cc);
        clear_all(neg);
        clear_all(fp);
        clear_all(sc);
        clear_all(pc);
        clear_all(cwm);
        unit.clear()
    }
    /// The memo below many binders is emptied: its keys and its answers name nodes of the engine.
    pub(crate) fn e_deep_forget(&mut self) {
        self.deep.clear();
        self.deep_words = 0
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
        #[cfg(audit)]
        self.audit_door(&[x, y]);
        let (s, t) = (self.cl.stop, self.cl.etop);
        let mut r = self.cw(x, y);
        if self.en.hit {
            r = self.e_plain([x, y], |k, [a, b]| k.def_eq(a, b))?
        }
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
        #[cfg(audit)]
        self.audit_door(&[x]);
        let mut y = self.e_whnf_clo(x);
        if self.en.hit {
            y = Cl { n: self.e_plain([x], |k, [a]| k.whnf(a))?, e: 0, k: 0 }
        }
        self.e_end()?;
        #[cfg(audit)]
        self.ask_whnf_of(x, y);
        Ok(y)
    }
    /// The type of a well typed term; nothing is checked.
    pub fn type_clo(&mut self, x: Cl) -> R<Cl> {
        self.e_begin();
        #[cfg(audit)]
        self.audit_door(&[x]);
        let mut y = self.e_type_clo(x);
        if self.en.hit {
            y = Cl { n: self.e_plain([x], |k, [a]| k.infer(a, false))?, e: 0, k: 0 }
        }
        self.e_end()?;
        #[cfg(audit)]
        self.ask_type_of(x, y);
        Ok(y)
    }
    /// The level l such that the well typed term x has type `Sort l`; reject when its type is no sort.
    pub fn sort_clo(&mut self, x: Cl) -> R<LevelId> {
        self.e_begin();
        #[cfg(audit)]
        self.audit_door(&[x]);
        let t = self.e_type_clo(x);
        let mut w = if self.en.over { t } else { self.e_whnf_clo(t) };
        if self.en.hit {
            w = Cl { n: self.e_plain([x], |k, [a]| k.infer(a, false).and_then(|t| k.whnf(t)))?, e: 0, k: 0 }
        }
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

    /// A number on the way is one that Lean's kernel refuses: the same question to the plain rules, on the nodes the
    /// closures stand for. They note it when Lean's kernel gets there, too (`Exprs::refused`).
    #[cold]
    #[inline(never)]
    fn e_plain<const N: usize, T>(&mut self, xs: [Cl; N], f: impl FnOnce(&mut Kernel, [u32; N]) -> R<T>) -> R<T> {
        self.e_begin();
        let ns = xs.map(|x| self.e_written(x, &mut IdMap::default()));
        self.e_end()?;
        // the variables the plain rules open are new ones; and they do not ask the engine (a build for tests)
        let depth = self.depth;
        self.depth = ns.iter().fold(depth.max(self.cl.chain.len() as u32), |m, &n| m.max(nd(n).cell as u32));
        let judge = std::mem::replace(&mut self.en.judge, true);
        let in_order = std::mem::replace(&mut self.ex.in_order, true);
        let r = f(self, ns);
        (self.depth, self.en.judge, self.ex.in_order) = (depth, judge, in_order);
        self.e_begin();
        r
    }
    /// The two terms that closures of the present context stand for, for a look (look.rs); None when there is too much to
    /// write.
    pub(crate) fn written_pair(&mut self, x: Cl, y: Cl) -> Option<[u32; 2]> {
        self.e_begin();
        self.en.write = crate::look::WRITTEN;
        let ns = [x, y].map(|x| self.e_written(x, &mut IdMap::default()));
        let left = std::mem::replace(&mut self.en.write, i64::MAX);
        self.look_spent((crate::look::WRITTEN - left) as u32);
        self.e_end().ok().map(|()| ns)
    }
    /// The term a closure stands for as it is written: `e_force` makes a step where a variable gets a lambda and
    /// arguments, and a term can lose a variable by that. Lean's kernel computes only what has none.
    pub(crate) fn e_written(&mut self, x: Cl, memo: &mut IdMap<(u32, u32), u32>) -> u32 {
        self.e_deep();
        if x.n == 0 {
            let c = self.cl.cells[self.cl.chain[x.e as usize] as usize];
            return if c.val == 0 { self.e_cell(x.e) } else { self.e_written(Cl { n: c.val, e: ctx_env(x.e as usize), k: 0 }, memo) };
        }
        let r = nd(x.n);
        if x.e | x.k == 0 || r.range == 0 && r.flags & F_LP == 0 || self.en.over {
            return x.n;
        }
        // only the closure asked for can have binders of the comparison
        if x.k == 0 {
            if let Some(&n) = memo.get(&(x.n, x.e)) {
                return n;
            }
        }
        let e = *env(x.e);
        // nothing behind the range is read
        let places = (x.k + e.len).min(r.extent());
        self.en.write -= 1 + places as i64 / 16;
        if self.en.write < 0 {
            self.en.over = true;
            return x.n;
        }
        let mut n = x.n;
        if e.ls != 0 {
            let (ps, ls) = self.lv.sub_parts(e.ls);
            n = self.inst_levels(n, &ps, ls)
        }
        // what stands for a variable that n does not read is not looked at
        let wide = r.range as u32 > crate::heap::MASK_BITS;
        let vs: Vec<u32> = (0..places)
            .rev()
            .map(|i| {
                if wide || r.mask >> i & 1 != 0 {
                    if i < x.k {
                        return self.e_local((self.en.ln as u32 - 1 - i) as usize);
                    }
                    let [n, e] = entry(x.e, i - x.k);
                    self.e_written(Cl { n, e, k: 0 }, memo)
                } else {
                    self.en.k.nat
                }
            })
            .collect();
        let n = self.instantiate_rev(n, &vs);
        if x.k == 0 {
            memo.insert((x.n, x.e), n);
        }
        n
    }
    /// Whoever asks the engine for anything it remembers begins here: when its nodes were dropped since, all of that is
    /// forgotten.
    #[inline(always)]
    pub(crate) fn e_era(&mut self) {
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
    /// The first number that no variable of the context has.
    #[inline(always)]
    pub(crate) fn e_above(&mut self) -> u32 {
        match self.cl.chain.last() {
            Some(&id) => self.e_serial(id, self.cl.chain.len() - 1)[2],
            None => 0,
        }
    }
    #[inline]
    fn e_begin(&mut self) {
        self.e_era();
        let above = self.e_above();
        let own = self.cl.stop;
        let e = &mut self.en;
        e.own = own;
        e.owned = 0;
        // Nothing before this line may build a closure: it would find an answer of the question before.
        if !e.once.is_empty() {
            e.once.clear()
        }
        e.lbase = above;
        e.ln = 0;
        e.lf = 0;
        e.ptop = DEPTH as u32;
        crate::engine_loop::loop_begin();
        e.sp = 0;
        e.th.clear();
        #[cfg(audit)]
        if !e.passed.is_empty() && !e.ask.on {
            limit("AUDIT: notes of a search for a field outlive it")
        }
        e.passed.clear();
        if !e.deep.is_empty() {
            e.e_deep_forget()
        }
        e.pairs.clear();
        e.over = false;
        e.dry = 0;
        e.trial = false;
        e.hit = false;
        e.dead = "";
        e.floor = u32::MAX;
        e.want = u32::MAX;
        e.wclo = false;
        e.locid = 0;
        e.left = QUESTION as i64;
        #[cfg(audit)]
        if e.ask.on {
            e.left = 1_000_000
        }
        // `cwm` says by these two numbers which question and which binder a pair was met under: neither may come again
        // while it holds one
        e.check = e.check.wrapping_add(1) & LAST_ROUND;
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
        #[cfg(any(audit, tiny))]
        let new = self.en.sig >> 32 != self.ex.era as u64;
        // Before the first question of a run nothing has written to any of it (whoever does comes here first, and an era
        // begins at 1), and it lies in pages that no one has touched: 140 MB that need no emptying. `from_engine` looks.
        if sig >> 32 != self.en.sig >> 32 && self.en.sig != 0 {
            self.en.forget()
        }
        // asked here and not in `forget`: that it did not run is an error, too
        #[cfg(any(audit, tiny))]
        if new {
            crate::gone::from_engine(&self.en)
        }
        self.en.sig = sig;
        crate::engine_loop::loop_ftab(self.ex.ftab);
        crate::engine_loop::loop_lists(self.lv.lists_known());
        crate::engine_loop::loop_tables(self.ex.atab, self.ex.etab, self.ex.efull);
        self.en.sp_min = self.stack_base - self.max_stack;
        crate::engine_loop::loop_stack(self.en.sp_min);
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
        // the two names the successor test of `e_side_of` looks for, marked once in their `Info`
        for n in [k.succ_name, k.add_name] {
            if n != NO_NAME && matches!(crate::info::inf(n).kind, K_DEF | K_CTOR) {
                crate::info::inf_mut(n).flags |= crate::info::I_SHOW
            }
        }
        self.en.k = k;
    }

    // ---------------------------------------------------------------------------------------------- small things all
    // parts use
    /// One step of work; true: stop.
    #[inline(always)]
    pub(crate) fn e_tick(&mut self) -> bool {
        self.en.steps += 1;
        self.en.left -= 1;
        if self.en.left < 0 {
            self.en.over = true;
            return true;
        }
        false
    }
    /// The work cannot go on: exit 2, whatever is around it.
    #[cold]
    #[inline(never)]
    pub(crate) fn e_dead(&mut self, why: &'static str) {
        // over is left < 0: make it so; steps stays exact and the implied limit is steps - 1
        self.en.left = -1;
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
        // machine code calls with an aligned stack: every one of its calls of Rust comes here first
        #[cfg(shadow)]
        if sp_now() & 15 != 0 {
            limit("AUDIT: the stack is not aligned")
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
    // Use all index bits even when the substitution table has over 64K slots.
    // The full node and substitution are still compared at the selected slot.
    #[inline(always)]
    fn const_place(n: u32, ls: u32) -> usize {
        unsafe { std::arch::x86_64::_mm_crc32_u32(ls, n) as usize & (NCB - 1) }
    }
    /// The substitution under which the type, value or rules of the constant node n are read, n itself being read under
    /// ls. The number of levels must be the number of parameters. The hit is inlined at the callers; the miss is cold.
    #[inline(always)]
    pub(crate) fn e_const_sub(&mut self, n: u32, i: &Info, ls: u32) -> u32 {
        if i.nup == 0 {
            return 0;
        }
        let r = nd(n);
        let ls = if r.flags & F_LP == 0 { 0 } else { ls };
        let s = Self::const_place(n, ls);
        // the table has NCB entries and s is masked; the key is the two words (n, ls)
        let e = unsafe { self.en.cc.get_unchecked(s) };
        let k = n as u64 | (ls as u64) << 32;
        if unsafe { std::ptr::read_unaligned(e.as_ptr() as *const u64) } == k {
            return e[2];
        }
        self.e_const_sub_miss(n, i, ls)
    }
    /// The miss of `e_const_sub`: the substitution is made and kept.
    #[cold]
    #[inline(never)]
    fn e_const_sub_miss(&mut self, n: u32, i: &Info, ls: u32) -> u32 {
        let r = nd(n);
        let l = self.lv.sub_list(r.b, ls);
        if self.lv.list(l).len() != i.nup as usize {
            limit("a constant with a wrong number of levels")
        }
        let x = self.lv.sub(i.up, l);
        if x >= 1 << 26 {
            limit("too many level substitutions")
        }
        let s = Self::const_place(n, ls);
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
            Err(e) => {
                audit_count::count(if self.en.ask.on { 3 } else { 2 });
                if !self.en.ask.on {
                    self.unjudged(&format!("{who}: no term for {x:?} {y:?}"), &e, 0, &[])
                }
            }
        }
    }
    /// The variables that the engine opens get their numbers from `lbase` on, and `lbase` is over the context's variables
    /// and those of the node asked about; nobody looks into its environments. A variable of such a number there would be
    /// the same node as one that the engine opens, where the types are the same, and x <= y would be y <= y. No question
    /// of a run has one: whoever puts something into an environment has it from this context.
    #[cfg(audit)]
    fn audit_door(&self, xs: &[Cl]) {
        if self.en.ask.on {
            return; // `ask_env` sees to it itself
        }
        let (mut seen, mut todo) = (IdSet::default(), xs.to_vec());
        while let Some(x) = todo.pop() {
            // n = 0 is a variable of the context by its place
            let r = nd(x.n);
            if x.n != 0 && r.cell as u32 > self.en.lbase {
                limit("AUDIT: a question to the engine holds a variable that is not of its context")
            }
            if x.n == 0 || x.e == 0 || r.range == 0 || !seen.insert((x.n, x.e)) {
                continue;
            }
            let wide = r.range as u32 > crate::heap::MASK_BITS;
            for i in x.k..(x.k + env(x.e).len).min(r.extent()) {
                if wide || r.mask >> i & 1 != 0 {
                    let [n, e] = entry(x.e, i - x.k);
                    todo.push(Cl { n, e, k: 0 })
                }
            }
        }
    }
    /// Whether another run audits this declaration (the nodes read so far say which one it is).
    #[cfg(audit)]
    #[inline(always)]
    pub fn audit_skip(&self) -> bool {
        if crate::walk::walk_both::quiet() {
            return true;
        }
        static mut LAST: (usize, bool) = (usize::MAX, false);
        // only whole types and values are asked about then (`audit_root`): where the plain rules accept both, nothing wrong
        // was accepted, whatever a question inside them would say
        if audit_count::now().1 != audit_count::ALL {
            return true;
        }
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
        let r = self.aside(|k| k.def_eq(a, b));
        self.en.judge = j;
        let took = self.steps - steps;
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
            Err(e) => {
                audit_count::count(2);
                self.unjudged(&format!("{who}: no answer for {a} {b}"), &e, took, &[a, b])
            }
        }
    }
    /// A yes that the judge could not judge, by the name of its declaration and with the reason. The names go into
    /// `LKE_AUDIT_ONLY`, a run of its own, where each gets more steps.
    #[cfg(audit)]
    pub fn unjudged(&self, what: &str, why: &Stop, steps: u64, terms: &[u32]) {
        let (Stop::Reject(m) | Stop::Decline(m)) = why;
        // as graphs: how many different nodes the terms have
        let (mut seen, mut todo) = (IdSet::default(), terms.to_vec());
        while let Some(n) = todo.pop() {
            let r = nd(n);
            if seen.insert(n) {
                match r.tag {
                    APP | LAM | PI => todo.extend([r.a, r.b]),
                    LET => todo.extend([r.a, r.b, r.c]),
                    PROJ => todo.push(r.c),
                    _ => {}
                }
            }
        }
        eprintln!(
            "audit: {what} | {m}, {steps} steps, {} nodes | in {}",
            seen.len(),
            self.nm.show(audit_count::now().0)
        )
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
            let v = self.unfilled(|k| k.e_cell(x.e));
            if nd(v).tag != CELL || nd(v).c != 0 {
                limit("AUDIT: a variable of the context is no variable")
            }
            if nd(v).a != t {
                self.audit_nodes("the type of a variable", nd(v).a, t)
            }
            self.unfilled(|k| {
                for j in 0..k.cl.chain.len() as u32 {
                    if j != x.e && k.cl.cells[k.cl.chain[j as usize] as usize].val == 0 && k.e_cell(j) == v {
                        limit("AUDIT: two variables of one context share a node")
                    }
                }
            });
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
    use crate::kernel::NameId;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static N: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    /// The declaration that is checked (a block: its first type), and what `LKE_AUDIT_ONLY`, a file with one name a
    /// line, says: not set, it is named, it is not.
    static mut NOW: (NameId, u8) = (0, ALL);
    pub const ALL: u8 = 0;
    pub const NAMED: u8 = 1;
    pub const OTHER: u8 = 2;
    static mut ONLY: Option<Option<std::collections::HashSet<String>>> = None;
    pub fn now() -> (NameId, u8) {
        unsafe { NOW }
    }
    pub fn begin(name: NameId, nm: &crate::name::Names) {
        unsafe {
            let only = (*std::ptr::addr_of_mut!(ONLY)).get_or_insert_with(|| {
                std::env::var("LKE_AUDIT_ONLY").ok().map(|f| {
                    let names = std::fs::read_to_string(f).expect("LKE_AUDIT_ONLY=FILE");
                    names.lines().map(str::to_string).collect()
                })
            });
            NOW = (name, only.as_ref().map_or(ALL, |o| if o.contains(&nm.show(name)) { NAMED } else { OTHER }));
            if NOW.1 == NAMED {
                eprintln!("audit: asks about {}", nm.show(name))
            }
        }
    }
    extern "C" {
        fn atexit(f: extern "C" fn()) -> i32;
    }
    extern "C" fn last() {
        let [q, a, n, m] = [0, 1, 2, 3].map(|i| N[i].load(Relaxed));
        eprintln!(
            "audit: over: {q} questions, {a} agree, {n} NOT JUDGED, and {m} inside made-up questions{}{}",
            if std::env::var_os("LKE_AUDIT_PART").is_some() { " in this part of the declarations" } else { "" },
            if std::env::var_os("LKE_AUDIT_ONLY").is_some() { ", ONLY about the declarations in LKE_AUDIT_ONLY" } else { "" }
        );
    }
    /// 0: a question, 1: the judge agrees, 2: no judgement, 3: no judgement in a question of `engine_audit`.
    pub fn count(i: usize) {
        if N[i].fetch_add(1, Relaxed) == 0 && i == 0 {
            unsafe { atexit(last) };
        }
    }
}
