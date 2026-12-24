//! What the shortcuts want to know of a node of the file before any declaration uses it.
//!
//! `Rec::c` of a CONST or APP ("td"): the node of the head constant's type reached after `nargs` manifest Pis. The
//! node's type, provided the node is well typed, is td read under the spine's arguments (its variable 0 is the last
//! one) and the levels of the constant. 0: the constant was not declared when the node was looked at, has another
//! number of level parameters, or its type shows too few Pis. `lpset(n)`: the exact set of level parameters below, as
//! an interned number; `lpset_within(set, up)` asks whether all are in a list. td is a statement about the type only.
//! That the arguments fit is `F_CLEAN` or the walk.
use crate::heap::*;
use crate::info::*;
use crate::kernel::*;
use crate::level::LNode;

/// The first names met as parameters that a plain word holds, one bit each. The tiny build holds 2, so that every path
/// is walked.
pub const PLAIN_BITS: u32 = if cfg!(tiny) { 2 } else { 31 };
/// Slots of the memo from a plain word to its interned set: a power of two.
const PLAIN_MEMO: usize = 1 << 14;
/// By file node: the body if the node is a PI, else 0.
pub const PIB: *mut u32 = PIB_AT as *mut u32;
pub const PIB_AT: usize = 0x3000_0000_0000;
#[inline(always)]
pub const fn pib(id: u32) -> *mut u32 {
    entry_of(PIB, id)
}
/// The reader's templates (`read_fast`): from the pattern of 32 bytes to the shape of the line, 0: none. Touched in a
/// few pages only.
pub const CLASS: *mut u16 = CLASS_AT as *mut u16;
pub const CLASS_AT: usize = PIB_AT + (32 << 30);

/// Interned sets of parameter names, each sorted by id. Equal numbers: equal sets, and the other way round.
///
/// `LPSETS[n]` is a word about a node: 0 = not there (no F_OK). Bit 31 = plain: the node is there, has F_TD, and its
/// parameters are among the first `PLAIN_BITS` names the checker met as parameters (`level_lps`); bits 0 .. 30 are the
/// complement of its set, bit i for the name of bit i. Not plain: bit 30 = there and has F_TD, bits 0 .. 29 = the
/// interned set's number + 1; LET, PROJ and NAT have bit 30 clear (they have no F_TD). Two plain words joined by `and`
/// give the complement of the union of their sets; that is what the loop of `read_fast` does.
pub struct Sets {
    sets: Vec<Box<[NameId]>>,
    table: crate::name::TextMap<Box<[NameId]>, u32>,
    /// Direct-mapped by the crc32 of the key (not of b with a as the seed: that depends on a ^ b alone); `read_fast`
    /// looks here, too. The key is the two words of a node's children (first << 32 | second), the value the word of
    /// their union; only pairs of words that are plain or have bit 30 (both children there, with td) are entered.
    pub unions: Vec<Union>,
    /// The same for pairs of interned set numbers (`union`).
    set_unions: Vec<Union>,
    of_level: Vec<u32>, // by level: its set + 1, 0: not known
    of_list: Vec<u32>,
    within: IdMap<u64, bool>, // (set, parameter list)
    /// By name: its bit among the first `PLAIN_BITS` met as parameters, + 1; 0: none.
    bits: Vec<u32>,
    /// The name of each bit, in order.
    bit_names: Vec<NameId>,
    /// By plain word: its interned set number; 0: empty (no plain word is 0).
    plain: Vec<(u32, u32)>,
}
/// Two sets (the first << 32 | the second) and their union.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Union {
    key: u64,
    set: u32,
}
pub const UNIONS: usize = if cfg!(tiny) { 2 } else { 1 << 16 };
impl Default for Sets {
    fn default() -> Sets {
        Sets {
            sets: vec![Box::new([])],
            table: std::iter::once((Box::from([]), 0)).collect(),
            // no pair of words is all ones twice: that is the fast path of the loop
            unions: vec![Union { key: u64::MAX, set: 0 }; UNIONS],
            set_unions: vec![Union { key: 0, set: 0 }; UNIONS],
            of_level: vec![],
            of_list: vec![],
            within: Default::default(),
            bits: vec![],
            bit_names: vec![],
            plain: vec![(0, 0); PLAIN_MEMO],
        }
    }
}
impl Sets {
    pub fn len(&self) -> usize {
        self.sets.len()
    }
    pub fn get(&self, s: u32) -> &[NameId] {
        &self.sets[s as usize]
    }
    fn intern(&mut self, v: Vec<NameId>) -> u32 {
        if let Some(&i) = self.table.get(&v[..]) {
            return i;
        }
        let i = self.sets.len() as u32;
        self.sets.push(v.clone().into());
        self.table.insert(v.into(), i);
        i
    }
    /// Gives a name a bit if it has none and there are bits left: the order `level_lps` meets them.
    #[inline(always)]
    fn param_bit(&mut self, p: NameId) {
        if p as usize >= self.bits.len() {
            crate::heap::longer(&mut self.bits, p as usize + 1)
        }
        if self.bits[p as usize] == 0 && self.bit_names.len() < PLAIN_BITS as usize {
            self.bit_names.push(p);
            self.bits[p as usize] = self.bit_names.len() as u32;
        }
    }
    /// The bits of a set's names among the first `PLAIN_BITS`; None: one is beyond.
    #[inline(always)]
    fn mask(&self, s: u32) -> Option<u32> {
        let mut m = 0u32;
        for &p in self.get(s) {
            let b = *self.bits.get(p as usize).unwrap_or(&0);
            if b == 0 {
                return None;
            }
            m |= 1 << (b - 1);
        }
        Some(m)
    }
    /// The word of a node that is there: `td`: it has F_TD.
    #[inline(always)]
    pub fn encode(&self, s: u32, td: bool) -> u32 {
        if td {
            if let Some(m) = self.mask(s) {
                return 0x8000_0000 | (0x7FFF_FFFF & !m);
            }
            0x4000_0000 | (s + 1)
        } else {
            s + 1
        }
    }
    /// The interned set number of a word; 0: none (not there, or no parameters).
    #[inline(always)]
    pub fn decode(&mut self, w: u32) -> u32 {
        if w == 0 {
            return 0;
        }
        if w & 0x8000_0000 == 0 {
            let s = (w & 0x3FFF_FFFF) - 1;
            return if (s as usize) < self.sets.len() { s } else { 0 };
        }
        let at = (w.wrapping_mul(0x9E37_79B9) >> (32 - PLAIN_MEMO.trailing_zeros())) as usize;
        let e = self.plain[at];
        if e.0 == w {
            return e.1;
        }
        self.decode_plain(w, at)
    }
    #[cold]
    #[inline(never)]
    fn decode_plain(&mut self, w: u32, at: usize) -> u32 {
        let mut v: Vec<NameId> = (0..PLAIN_BITS).filter(|i| w >> i & 1 == 0).map(|i| self.bit_names[i as usize]).collect();
        v.sort_unstable();
        let s = self.intern(v);
        self.plain[at] = (w, s);
        s
    }
    /// The set of level parameters below a node of the file, exact, as the number of an interned set. 0: the empty set.
    #[inline(always)]
    pub fn lpset(&mut self, n: u32) -> u32 {
        debug_assert!(is_file(n));
        self.decode(unsafe { *lps(n) })
    }
    #[inline(always)]
    pub fn union(&mut self, a: u32, b: u32) -> u32 {
        if a == b || b == 0 {
            return a;
        }
        if a == 0 {
            return b;
        }
        let key = (a as u64) << 32 | b as u64;
        let at = unsafe { std::arch::x86_64::_mm_crc32_u64(0, key) } as usize & (UNIONS - 1);
        let u = unsafe { *self.set_unions.get_unchecked(at) };
        if u.key == key {
            u.set
        } else {
            self.union_new(a, b, at)
        }
    }
    #[cold]
    #[inline(never)]
    fn union_new(&mut self, a: u32, b: u32, at: usize) -> u32 {
        // the templates may ask for what no node has: such lines are read again
        if a.max(b) as usize >= self.sets.len() {
            return 0;
        }
        let mut v = [&self.sets[a as usize][..], &self.sets[b as usize][..]].concat();
        v.sort_unstable();
        v.dedup();
        let r = self.intern(v);
        self.set_unions[at] = Union { key: (a as u64) << 32 | b as u64, set: r };
        r
    }
    /// The word of a node over two children with the words `x` (first) and `y` (second): the union of their sets; the
    /// node has F_TD. Pairs of words that are plain or have bit 30 are kept in `unions` for the loop.
    pub fn union_words(&mut self, x: u32, y: u32) -> u32 {
        let (a, b) = (self.decode(x), self.decode(y));
        let s = self.union(a, b);
        let w = self.encode(s, true);
        if x & 0xC000_0000 != 0 && y & 0xC000_0000 != 0 {
            let key = (x as u64) << 32 | y as u64;
            let at = unsafe { std::arch::x86_64::_mm_crc32_u64(0, key) } as usize & (UNIONS - 1);
            self.unions[at] = Union { key, set: w };
        }
        w
    }
}

#[derive(Default)]
pub struct Facts {
    pub lp: Sets,
    /// nodes below this id came before the last declaration's line
    pub done: u32,
    /// the first CONST since then that was not declared yet: td is looked at again when the line was an inductive
    /// block. 0: none
    pub unknown: u32,
    /// Debugging: the reader works alone, `pair_block` is not called
    pub alone: bool,
}

impl Kernel {
    /// The parameters of a level, as a set.
    pub fn level_lps(&mut self, l: LevelId) -> u32 {
        if let Some(&s) = self.facts.lp.of_level.get(l as usize) {
            if s != 0 {
                return s - 1;
            }
        }
        let s = if !self.lv.has_param(l) {
            0
        } else {
            crate::tables::deep();
            match self.lv.get(l) {
                LNode::Zero => 0,
                LNode::Param(p) => {
                    self.facts.lp.param_bit(p);
                    self.facts.lp.intern(vec![p])
                }
                LNode::Succ(a) => self.level_lps(a),
                LNode::Max(a, b) | LNode::IMax(a, b) => {
                    let (a, b) = (self.level_lps(a), self.level_lps(b));
                    self.facts.lp.union(a, b)
                }
            }
        };
        let v = &mut self.facts.lp.of_level;
        if v.len() <= l as usize {
            crate::heap::longer(v, l as usize + 1)
        }
        v[l as usize] = s + 1;
        s
    }
    pub fn list_lps(&mut self, ls: LevelsId) -> u32 {
        if let Some(&s) = self.facts.lp.of_list.get(ls as usize) {
            if s != 0 {
                return s - 1;
            }
        }
        let mut s = 0;
        for i in 0..self.lv.list(ls).len() {
            let l = self.level_lps(self.lv.list(ls)[i]);
            s = self.facts.lp.union(s, l);
        }
        let v = &mut self.facts.lp.of_list;
        if v.len() <= ls as usize {
            crate::heap::longer(v, ls as usize + 1)
        }
        v[ls as usize] = s + 1;
        s
    }
    /// Is each parameter of the set in the list `up` (`Levels::params_id`)? Condition 12, for the root of a type or
    /// value.
    pub fn lpset_within(&mut self, set: u32, up: u32) -> bool {
        if set == 0 {
            return true;
        }
        let key = (set as u64) << 32 | up as u64;
        if let Some(&b) = self.facts.lp.within.get(&key) {
            return b;
        }
        let ps = self.lv.params(up);
        let b = self.facts.lp.get(set).iter().all(|p| ps.contains(p));
        self.facts.lp.within.insert(key, b);
        b
    }
    /// What the plain reader owes to a node it has just made: td, the word of its set of parameters, `PIB`. The word
    /// is joined as the loop of `read_fast` joins it: two plain children by `and` (no set is interned), else through
    /// `union_words`; so both readers intern the same sets in the same order.
    pub fn node_facts(&mut self, n: u32) {
        let r = nd(n);
        let w = if r.flags & F_LP == 0 {
            self.facts.lp.encode(0, r.flags & F_TD != 0)
        } else {
            match r.tag {
                SORT => {
                    let s = self.level_lps(r.a);
                    self.facts.lp.encode(s, true)
                }
                CONST => {
                    let s = self.list_lps(r.b);
                    self.facts.lp.encode(s, true)
                }
                APP | LAM | PI => {
                    let (x, y) = unsafe { (*lps(r.a), *lps(r.b)) };
                    if x & y & 0x8000_0000 != 0 {
                        x & y
                    } else {
                        self.facts.lp.union_words(x, y)
                    }
                }
                LET => {
                    let (x, y, z) = unsafe { (*lps(r.a), *lps(r.b), *lps(r.c)) };
                    let (a, b, c) = (self.facts.lp.decode(x), self.facts.lp.decode(y), self.facts.lp.decode(z));
                    let s = self.facts.lp.union(a, b);
                    let s = self.facts.lp.union(s, c);
                    self.facts.lp.encode(s, false)
                }
                PROJ => {
                    let x = unsafe { *lps(r.c) };
                    let s = self.facts.lp.decode(x);
                    self.facts.lp.encode(s, false)
                }
                _ => 0,
            }
        };
        unsafe {
            *lps(n) = w;
            *pib(n) = if r.tag == PI { r.b } else { 0 };
        }
        self.set_types(n, n + NU);
    }
    /// The number of a node's type read off its function: see `Rec::c`.
    #[inline(always)]
    pub fn app_td(f: &Rec) -> u32 {
        if f.flags & F_TD != 0 {
            unsafe { *pib(f.c) }
        } else {
            0
        }
    }
    /// `pair` looks at the nodes of a block. Called when a declaration's line begins, never while a block is half
    /// added: what is visible here stays visible (condition 1). False: a node repeats an earlier one (`Exprs::enter`).
    pub fn new_nodes(&mut self) -> bool {
        let (first, last) = (self.facts.done.max(id_of(1)), self.ex.nfile);
        // a planted error: numbers for nodes that may be read again
        #[cfg(flow_attack)]
        if crate::shape::broken("sh_early") {
            for n in ids(first, last) {
                if nd(n).range != 0 && nd(n).tag != BVAR {
                    unsafe { crate::shape::one_shape(n, n, first) };
                }
            }
        }
        if !self.ex.dedup && std::mem::take(&mut self.ex.repeats) {
            return false;
        }
        if self.facts.unknown < first {
            self.facts.unknown = 0
        }
        self.facts.done = last;
        // the templates make records without `heap::facts`
        #[cfg(audit)]
        for n in ids(first, last) {
            let r = nd(n);
            if !crate::heap::flags_stand(n) {
                limit(&format!("AUDIT: the flags of node {n} are not those of its parts"))
            }
            let body = match r.tag {
                LAM | PI => r.b,
                LET => r.c,
                _ => continue,
            };
            if nd(body).extent() as usize >= crate::clo::DEPTH {
                limit(&format!("AUDIT: the binder {n} over an unsupported range"))
            }
        }
        if !self.facts.alone {
            self.pair_block(first, last)
        }
        true
    }
    /// After an inductive block: its constants stood in nodes that came before the block's line.
    pub fn new_block(&mut self) {
        let first = std::mem::take(&mut self.facts.unknown);
        if first != 0 {
            self.set_types(first, self.facts.done);
            if !self.facts.alone {
                self.pair_block(first, self.facts.done)
            }
        }
    }
    /// td of the nodes first .. last, in their order.
    pub fn set_types(&mut self, first: u32, last: u32) {
        for n in ids(first, last) {
            let r = nd(n);
            let td = match r.tag {
                CONST => {
                    let i = inf(r.a);
                    if i.kind == K_NONE {
                        if self.facts.unknown == 0 {
                            self.facts.unknown = n
                        }
                        0
                    } else if self.lv.list(r.b).len() as u32 == i.nup {
                        i.ty
                    } else {
                        0
                    }
                }
                APP => Self::app_td(nd(r.a)),
                _ => continue,
            };
            if td != r.c {
                set_td(n, td)
            }
        }
    }
}
