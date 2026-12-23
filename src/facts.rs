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

/// The set of level parameters below a node of the file, exact, as the number of an interned set. 0: the empty set.
#[inline(always)]
pub fn lpset(n: u32) -> u32 {
    debug_assert!(is_file(n));
    unsafe { *lps(n) }
}
/// The reader's templates (`read_fast`): from the pattern of 32 bytes to the shape of the line, 0: none. Touched in a
/// few pages only.
pub const CLASS: *mut u8 = (0x3000_0000_0000u64 + (16 << 30)) as *mut u8;

pub fn map_facts() {
    map_fixed(CLASS as usize, 1usize << 32);
}

/// Interned sets of parameter names, each sorted by id. Equal numbers: equal sets, and the other way round.
pub struct Sets {
    sets: Vec<Box<[NameId]>>,
    table: crate::name::TextMap<Box<[NameId]>, u32>,
    /// Direct-mapped by the crc32 of the key (not of b with a as the seed: that depends on a ^ b alone); `read_fast`
    /// looks here, too.
    pub unions: Vec<Union>,
    of_level: Vec<u32>, // by level: its set + 1, 0: not known
    of_list: Vec<u32>,
    within: IdMap<u64, bool>, // (set, parameter list)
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
            unions: vec![Union { key: 0, set: 0 }; UNIONS],
            of_level: vec![],
            of_list: vec![],
            within: Default::default(),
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
        let u = unsafe { *self.unions.get_unchecked(at) };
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
        self.unions[at] = Union { key: (a as u64) << 32 | b as u64, set: r };
        r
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
            match self.lv.get(l) {
                LNode::Zero => 0,
                LNode::Param(p) => self.facts.lp.intern(vec![p]),
                LNode::Succ(a) => self.level_lps(a),
                LNode::Max(a, b) | LNode::IMax(a, b) => {
                    let (a, b) = (self.level_lps(a), self.level_lps(b));
                    self.facts.lp.union(a, b)
                }
            }
        };
        let v = &mut self.facts.lp.of_level;
        if v.len() <= l as usize {
            v.resize(l as usize + 1, 0)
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
            v.resize(ls as usize + 1, 0)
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
    /// What the plain reader owes to a node it has just made: td and the set of parameters.
    pub fn node_facts(&mut self, n: u32) {
        let r = nd(n);
        let s = if r.flags & F_LP == 0 {
            0
        } else {
            match r.tag {
                SORT => self.level_lps(r.a),
                CONST => self.list_lps(r.b),
                APP | LAM | PI => self.facts.lp.union(lpset(r.a), lpset(r.b)),
                LET => {
                    let s = self.facts.lp.union(lpset(r.a), lpset(r.b));
                    self.facts.lp.union(s, lpset(r.c))
                }
                PROJ => lpset(r.c),
                _ => 0,
            }
        };
        unsafe {
            *lps(n) = s;
        }
        self.set_types(n, n + NU);
    }
    /// The number of a node's type read off its function: see `Rec::c`.
    #[inline(always)]
    pub fn app_td(f: &Rec) -> u32 {
        if f.flags & F_TD != 0 {
            let t = nd(f.c);
            if t.tag == PI { t.b } else { 0 }
        } else {
            0
        }
    }
    /// `pair` looks at the nodes of a block. Called when a declaration's line begins, never while a block is half
    /// added: what is visible here stays visible (condition 1). False: a node repeats an earlier one (`Exprs::enter`).
    pub fn new_nodes(&mut self) -> bool {
        let (first, last) = (self.facts.done.max(id_of(1)), self.ex.nfile);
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
            let body = match r.tag {
                LAM | PI => r.b,
                LET => r.c,
                _ => continue,
            };
            if nd(body).range == RANGE_MAX {
                let left = nd(body).extent() - 1;
                if (r.range as u32) < left.min(RANGE_MAX as u32) {
                    limit("AUDIT: truncated binder range")
                }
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
