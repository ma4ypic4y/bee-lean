//! Universe levels: interned, compared completely.
use crate::kernel::*;
use std::arch::x86_64::*;
use std::hash::BuildHasherDefault;

type HashMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<LevelHasher>>;
type HashSet<K> = std::collections::HashSet<K, BuildHasherDefault<LevelHasher>>;
/// Keys are a few ids: one multiplication a word. (An export can make keys clash; that costs time and changes no
/// answer.)
#[derive(Default, Clone, Copy)]
pub struct LevelHasher(u64);
impl std::hash::Hasher for LevelHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0 ^ self.0 >> 29
    }
    #[inline]
    fn write(&mut self, b: &[u8]) {
        for c in b.chunks(8) {
            let mut w = [0; 8];
            w[..c.len()].copy_from_slice(c);
            self.write_u64(u64::from_le_bytes(w));
        }
    }
    #[inline]
    fn write_u32(&mut self, x: u32) {
        self.write_u64(x as u64)
    }
    #[inline]
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64)
    }
    #[inline]
    fn write_isize(&mut self, x: isize) {
        self.write_u64(x as u64)
    }
    #[inline]
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(23) ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}
/// Levels, lists and substitutions have numbers below this: others pack such a number with six bits more into 32
/// (engine_inst.rs).
const IDS_MAX: usize = if cfg!(tiny) { 1 << 15 } else { 1 << 26 };
const NONE: u32 = u32::MAX;
/// A direct-mapped memo from two ids to one. The whole key is kept; key 0 never occurs (s = 0 is answered before).
pub const LIST_BITS: u32 = Memo2::<19>::B;
struct Memo2<const BITS: u32>(Box<[(u64, u32)]>);
impl<const BITS: u32> Memo2<BITS> {
    /// `--cfg tiny`: entries push each other out all the time
    const B: u32 = if cfg!(tiny) { 2 } else { BITS };
    fn new() -> Self {
        Memo2(vec![(0, 0); 1 << Self::B].into_boxed_slice())
    }
    #[inline(always)]
    fn at(a: u32, s: u32) -> (usize, u64) {
        let k = (s as u64) << 32 | a as u64;
        ((k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - Self::B)) as usize, k)
    }
    #[inline(always)]
    fn get(&self, a: u32, s: u32) -> Option<u32> {
        let (i, k) = Self::at(a, s);
        let e = unsafe { self.0.get_unchecked(i) }; // i has B bits
        if e.0 == k {
            Some(e.1)
        } else {
            None
        }
    }
    #[inline(always)]
    fn put(&mut self, a: u32, s: u32, r: u32) {
        let (i, k) = Self::at(a, s);
        unsafe { *self.0.get_unchecked_mut(i) = (k, r) }; // i has B bits, the table has 1 << B places
    }
}
/// No name twice.
pub fn distinct(ps: &[NameId]) -> bool {
    if ps.len() <= 16 {
        return (1..ps.len()).all(|i| !ps[..i].contains(&ps[i]));
    }
    let mut seen: IdSet<NameId> = IdSet::default();
    ps.iter().all(|&p| seen.insert(p))
}
/// A set of ids that knows where equal content already has one: open addressing, id + 1 in each slot, at most half
/// full.
struct Index(Vec<u32>);
impl Index {
    /// The id for which `same` says yes, or the place for a new one.
    #[inline(always)]
    fn find(&self, h: u64, same: impl Fn(u32) -> bool) -> Result<u32, usize> {
        let mask = self.0.len() - 1;
        let mut i = h as usize & mask;
        loop {
            let e = self.0[i];
            if e == 0 {
                return Err(i);
            }
            if same(e - 1) {
                return Ok(e - 1);
            }
            i = (i + 1) & mask;
        }
    }
    /// Put id at `slot`; `n` ids are in then. `hash` for the case that the table grows.
    fn put(&mut self, slot: usize, id: u32, n: usize, hash: impl Fn(u32) -> u64) {
        self.0[slot] = id + 1;
        if n * 2 <= self.0.len() {
            return;
        }
        let mask = self.0.len() * 2 - 1;
        let old = std::mem::take(&mut self.0);
        crate::heap::longer(&mut self.0, mask + 1);
        for e in old {
            if e == 0 {
                continue;
            }
            let mut i = hash(e - 1) as usize & mask;
            // i is masked by mask = len - 1
            while unsafe { *self.0.get_unchecked(i) } != 0 {
                i = (i + 1) & mask
            }
            unsafe { *self.0.get_unchecked_mut(i) = e };
        }
    }
}
#[inline(always)]
fn crc(h: u64, x: u64) -> u64 {
    unsafe { std::arch::x86_64::_mm_crc32_u64(h, x) }
}
#[inline(always)]
fn hash_node(n: LNode) -> u64 {
    let (t, a, b) = match n {
        LNode::Zero => (0, 0, 0),
        LNode::Succ(a) => (1, a, 0),
        LNode::Max(a, b) => (2, a, b),
        LNode::IMax(a, b) => (3, a, b),
        LNode::Param(p) => (4, p, 0),
    };
    crc(t, a as u64 | (b as u64) << 32)
}
#[inline(always)]
fn hash_list(ls: &[LevelId]) -> u64 {
    ls.iter().fold(ls.len() as u64, |h, &x| crc(h, x as u64))
}
/// Eight words at p, the first of a list in `pool`: `mk_list_new` keeps eight words behind the last list inside the
/// allocation, and whoever compares them leaves out the lanes behind the list's length (`lanes`).
#[inline(always)]
unsafe fn eight(p: *const LevelId) -> __m256i {
    _mm256_loadu_si256(p as *const __m256i)
}
/// Bit i: lane i < n of v holds what lane i of w does. n is 8 at most.
#[inline(always)]
fn lanes(v: __m256i, w: __m256i, n: usize) -> u32 {
    let m = unsafe { _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, w))) };
    m as u32 & ((1u32 << n) - 1)
}
#[inline(always)]
fn all_lanes(x: LevelId) -> __m256i {
    unsafe { _mm256_set1_epi32(x as i32) }
}
/// The word at p in all eight lanes, straight from memory. Who needs it as a number, too, reads it again (`read_volatile`:
/// else the compiler would take both through a register, two instructions a level).
#[inline(always)]
unsafe fn eight_of(p: *const LevelId) -> __m256i {
    _mm256_broadcastd_epi32(_mm_loadu_si32(p as *const u8))
}
/// Whether two nodes are the same, written out so that a caller's literal variant compares only its fields.
#[inline(always)]
fn same_node(x: LNode, n: LNode) -> bool {
    match (x, n) {
        (LNode::Zero, LNode::Zero) => true,
        (LNode::Succ(a), LNode::Succ(b)) => a == b,
        (LNode::Max(a, b), LNode::Max(c, d)) => a == c && b == d,
        (LNode::IMax(a, b), LNode::IMax(c, d)) => a == c && b == d,
        (LNode::Param(a), LNode::Param(b)) => a == b,
        _ => false,
    }
}

/// The levels of a constant are asked for when it is declared, so its substitution has every parameter that stands in its
/// type, value and rules (condition 13). One that is not there: no answer, never the parameter itself.
#[cold]
#[inline(never)]
pub fn missing(l: LevelId) -> LevelId {
    #[cfg(audit)]
    if KEEPS.get() {
        return l;
    }
    crate::heap::limit("a level parameter that the substitution does not have")
}

// The audit asks about pairs that it makes itself, from any terms and substitutions; in these a parameter stays
// (`audit_walk`). What is answered so stays in `level_memo`, and a real question that misses the same parameter would be
// answered from there: in this build `audit_params` says it, where the declaration is kept.
#[cfg(audit)]
thread_local! {
    pub static KEEPS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LNode {
    Zero,
    Succ(LevelId),
    Max(LevelId, LevelId),
    IMax(LevelId, LevelId),
    Param(NameId),
}

/// Room for `collect_atoms` to work in.
#[derive(Default)]
struct Room {
    a: Vec<(NameId, u32)>,
    b: Vec<(NameId, u32)>,
    seen: Vec<(LevelId, u32)>,
    stack: Vec<(LevelId, u32)>,
}

/// One level's record, in one place: the node, its flags, `plus`, `succ_of` and its normal form. 32 bytes.
#[derive(Clone, Copy)]
struct Node {
    node: LNode,
    /// l = base + off, with the greatest off: what stands below all `Succ`
    plus: (LevelId, u32),
    /// the number of `Succ(l)`, or NONE until `mk` has made or found it. Levels are never changed or freed, so an entry
    /// once written is `mk(Succ(l))` for ever. (A twin of `made` is not `mk(Succ(l))`: only `mk` writes it.)
    succ_of: u32,
    /// the normal form (`canon`); NONE: not made yet
    canon: LevelId,
    has_param: bool,
    has_imax: bool,
}

pub struct Levels {
    nodes: Vec<Node>,
    table: Index,
    lists: Vec<(u32, u32)>, // begin and length in `pool`
    pool: Vec<LevelId>,
    /// the list that holds this level alone, by level number; NONE: not made yet. Exact, not a cache: its key is the
    /// level number, and an entry is never wrong later because levels and lists are never changed or freed and
    /// `mk_list` interns `[x]` once. One place per level (as `canon` and `plus`), also in the build `tiny`.
    single: Vec<LevelsId>,
    /// room for `canon_slow`, empty between two calls
    way: Vec<LevelId>,
    list_table: Index,
    list_has_param: Vec<bool>,
    /// the list of the normal forms (`canon`) of a list's levels; NONE: not made yet
    list_canon: Vec<LevelsId>,
    one: LevelId,
    /// see `made`
    twins: HashMap<LevelId, LevelId>,
    /// by id: a line of the file has given this level
    lines: Vec<bool>,
    /// two lines of the file have given one level
    pub twice: bool,
    resolved: HashMap<LevelId, LevelId>,
    leq_cache: HashMap<(LevelId, LevelId), bool>,
    eq_cache: HashMap<(LevelId, LevelId), bool>,
    params: Vec<Vec<NameId>>, // parameter lists; 0: the empty one
    /// the list that names the parameters of a parameter list, each once and in their order: under a substitution it
    /// becomes the substitution's own list
    own: Vec<LevelsId>,
    params_table: HashMap<Vec<NameId>, u32>,
    subs: Vec<(u32, LevelsId)>, // substitutions; 0: the identity
    subs_table: Index,
    /// in front of `subs_table`, by (list + 1, params); `sub_level`, `sub_list` by (level or list, substitution)
    sub_memo: Memo2<16>,
    level_memo: Memo2<18>,
    list_memo: Memo2<19>,
    room: Room,
}

#[allow(unused_variables)]
impl Levels {
    /// The normal form of l: a level of the same value whatever the parameters are, so l and m are equal if `canon(l)
    /// == canon(m)`. Different ones say nothing: `eq` decides.
    /// The form: a constant, or `max(e1, max(e2, ..))` with e = base + off, bases in ascending order of their numbers,
    /// each base once. A base is 0 (its e is a constant, left out when another off is as large), a parameter, or an
    /// `imax a b` in normal forms where b may be 0 and may be not.
    #[inline(always)]
    pub fn canon(&mut self, l: LevelId) -> LevelId {
        let c = self.nodes[l as usize].canon;
        if c != NONE {
            c
        } else {
            self.canon_slow(l)
        }
    }
    /// A level may be as deep as the file is long: no call of itself. The parts of a level first, the left one before
    /// the right one; `way` holds what waits for its parts.
    #[inline(never)]
    fn canon_slow(&mut self, l: LevelId) -> LevelId {
        let mut way = std::mem::take(&mut self.way);
        way.push(l);
        while let Some(&x) = way.last() {
            let open = |a: LevelId| self.nodes[a as usize].canon == NONE;
            let next = match self.get(x) {
                LNode::Zero | LNode::Param(_) => None,
                LNode::Succ(a) => Some(a).filter(|&a| open(a)),
                LNode::Max(a, b) | LNode::IMax(a, b) => [a, b].into_iter().find(|&a| open(a)),
            };
            match next {
                Some(a) => way.push(a),
                None => {
                    self.canon_of_parts(x);
                    way.pop();
                }
            }
        }
        self.way = way;
        self.nodes[l as usize].canon
    }
    /// The normal form of l, whose parts have theirs.
    #[inline(always)]
    fn canon_of_parts(&mut self, l: LevelId) {
        let r = match self.get(l) {
            LNode::Zero | LNode::Param(_) => l,
            LNode::Succ(a) => {
                // max(e, f) + 1 = max(e + 1, f + 1)
                let mut parts = Vec::new();
                let a = self.nodes[a as usize].canon;
                if !matches!(self.get(a), LNode::Max(..)) {
                    self.mk(LNode::Succ(a))
                } else {
                    self.parts(a, &mut parts);
                    for e in &mut parts {
                        *e = self.mk(LNode::Succ(*e))
                    }
                    self.join(&parts)
                }
            }
            LNode::Max(a, b) => {
                let (a, b) = (self.nodes[a as usize].canon, self.nodes[b as usize].canon);
                self.canon_max(a, b)
            }
            LNode::IMax(a, b) => {
                let (a, b) = (self.nodes[a as usize].canon, self.nodes[b as usize].canon);
                // imax a 0 = 0. imax 0 b = imax 1 b = imax b b = b, whether b is 0 or not
                if b == 0 || a == 0 || a == self.one || a == b {
                    b
                }
                // a part of b is a successor: b is never 0
                else if self.at_least_one(b) {
                    self.canon_max(a, b)
                } else {
                    self.mk(LNode::IMax(a, b))
                }
            }
        };
        // `leq` does not ask for normal forms
        #[cfg(audit)]
        if !self.leq(l, r) || !self.leq(r, l) {
            crate::heap::limit("AUDIT: the normal form of a level is another level")
        }
        self.nodes[l as usize].canon = r;
        self.nodes[r as usize].canon = r;
    }
    /// Whether some part of a normal form is e + 1. No: nothing is said.
    fn at_least_one(&self, mut l: LevelId) -> bool {
        loop {
            match self.get(l) {
                LNode::Max(a, b) => {
                    if self.nodes[a as usize].plus.1 > 0 {
                        return true;
                    }
                    l = b
                }
                _ => return self.nodes[l as usize].plus.1 > 0,
            }
        }
    }
    fn parts(&self, mut l: LevelId, to: &mut Vec<LevelId>) {
        while let LNode::Max(a, b) = self.get(l) {
            to.push(a);
            l = b
        }
        to.push(l);
    }
    /// The parts of a normal form put together again.
    fn join(&mut self, parts: &[LevelId]) -> LevelId {
        let (&last, rest) = parts.split_last().unwrap();
        rest.iter().rev().fold(last, |r, &e| self.mk(LNode::Max(e, r)))
    }
    fn canon_max(&mut self, a: LevelId, b: LevelId) -> LevelId {
        if a == b || b == 0 {
            return a;
        }
        if a == 0 {
            return b;
        }
        let (mut x, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new());
        self.parts(a, &mut x);
        self.parts(b, &mut y);
        let (mut i, mut j, mut top) = (0, 0, 0);
        while i < x.len() || j < y.len() {
            let (e, f) = (x.get(i).map(|&e| self.nodes[e as usize].plus), y.get(j).map(|&f| self.nodes[f as usize].plus));
            let left = match (e, f) {
                (Some(e), Some(f)) if e.0 == f.0 => {
                    let l = e.1 >= f.1;
                    i += 1;
                    j += 1;
                    z.push(if l { x[i - 1] } else { y[j - 1] });
                    continue;
                }
                (Some(e), Some(f)) => e.0 < f.0,
                (e, _) => e.is_some(),
            };
            if left {
                z.push(x[i]);
                i += 1
            } else {
                z.push(y[j]);
                j += 1
            }
        }
        for &e in &z {
            let (b, k) = self.nodes[e as usize].plus;
            if b != 0 {
                top = top.max(k)
            }
        }
        // a constant is the first part, because 0 is the smallest number; the others are at least their off
        if z.len() > 1 {
            let (b, k) = self.nodes[z[0] as usize].plus;
            if b == 0 && k <= top {
                z.remove(0);
            }
        }
        self.join(&z)
    }
    /// Id 0 is `Zero`; list id 0 is the empty list.
    pub fn new() -> Levels {
        let mut lv = Levels {
            nodes: Vec::new(),
            table: Index(vec![0; 1 << 10]),
            lists: Vec::new(),
            pool: Vec::new(),
            single: Vec::new(),
            way: Vec::new(),
            list_table: Index(vec![0; 1 << 10]),
            list_has_param: Vec::new(),
            list_canon: Vec::new(),
            one: 0,
            resolved: HashMap::default(),
            leq_cache: HashMap::default(),
            eq_cache: HashMap::default(),
            twins: HashMap::default(),
            lines: vec![],
            twice: false,
            params: vec![vec![]],
            own: vec![0],
            params_table: HashMap::from_iter([(vec![], 0)]),
            subs: vec![(0, 0)],
            subs_table: Index(vec![0; 1 << 10]),
            sub_memo: Memo2::new(),
            level_memo: Memo2::new(),
            list_memo: Memo2::new(),
            room: Room::default(),
        };
        let z = lv.mk(LNode::Zero);
        debug_assert_eq!(z, 0);
        lv.one = lv.mk(LNode::Succ(z));
        let empty = lv.mk_list(&[]);
        debug_assert_eq!(empty, 0);
        lv
    }

    /// A line of the file gives this level.
    pub fn line(&mut self, l: LevelId) {
        if self.lines.len() <= l as usize {
            self.lines.resize(l as usize + 1, false)
        }
        self.twice |= std::mem::replace(&mut self.lines[l as usize], true)
    }

    /// These lines are read once more.
    pub fn lines_back(&mut self, ls: &[LevelId]) {
        for &l in ls {
            self.lines[l as usize] = false
        }
    }

    /// Interns the node as it is (no simplification), so that ids are equal iff the levels are syntactically equal (but
    /// for those of `made`). The probe is inlined so that a caller's literal variant gives the hash and the comparison
    /// without the tag switch; a new node goes out of line. `succ_of` is filled here, where `Succ(a)` is made or found.
    #[inline(always)]
    pub fn mk(&mut self, n: LNode) -> LevelId {
        // the probe of `Index::find` written out: no closure to outline; every id in `table` is below `nodes.len()`
        let mask = self.table.0.len() - 1;
        let mut i = hash_node(n) as usize & mask;
        loop {
            let e = unsafe { *self.table.0.get_unchecked(i) };
            if e == 0 {
                return self.mk_new(n, i);
            }
            if same_node(unsafe { self.nodes.get_unchecked((e - 1) as usize).node }, n) {
                return e - 1;
            }
            i = (i + 1) & mask;
        }
    }
    #[inline(never)]
    fn mk_new(&mut self, n: LNode, slot: usize) -> LevelId {
        let id = self.push(n);
        let nodes = &self.nodes;
        self.table.put(slot, id, nodes.len(), |i| hash_node(unsafe { nodes.get_unchecked(i as usize).node }));
        if let LNode::Succ(a) = n {
            self.nodes[a as usize].succ_of = id;
        }
        id
    }
    /// A new number for this level, though it may be written like another one: `copied_levels` (copies.rs) has to tell
    /// them apart. `written` gives the common number of all that are written alike.
    pub fn made(&mut self, n: LNode) -> LevelId {
        let as_written = match n {
            LNode::Zero | LNode::Param(_) => n,
            LNode::Succ(a) => LNode::Succ(self.written(a)),
            LNode::Max(a, b) => LNode::Max(self.written(a), self.written(b)),
            LNode::IMax(a, b) => LNode::IMax(self.written(a), self.written(b)),
        };
        let w = self.mk(as_written);
        let id = self.push(n);
        self.twins.insert(id, w);
        id
    }
    /// `made` was never needed.
    pub fn all_as_read(&self) -> bool {
        self.twins.is_empty()
    }
    pub fn written(&self, l: LevelId) -> LevelId {
        self.twins.get(&l).copied().unwrap_or(l)
    }
    fn push(&mut self, n: LNode) -> LevelId {
        let id = self.nodes.len() as LevelId;
        if id as usize >= IDS_MAX {
            crate::heap::limit("too many levels")
        }
        // a and b are level ids below `nodes.len()`: their records lie in the vector
        let (hp, hi, pl) = match n {
            LNode::Zero => (false, false, (id, 0)),
            LNode::Param(_) => (true, false, (id, 0)),
            LNode::Succ(a) => unsafe {
                let r = self.nodes.get_unchecked(a as usize);
                (r.has_param, r.has_imax, (r.plus.0, r.plus.1 + 1))
            },
            LNode::Max(a, b) => unsafe {
                let (ra, rb) = (self.nodes.get_unchecked(a as usize), self.nodes.get_unchecked(b as usize));
                (ra.has_param || rb.has_param, ra.has_imax || rb.has_imax, (id, 0))
            },
            LNode::IMax(a, b) => unsafe {
                let (ra, rb) = (self.nodes.get_unchecked(a as usize), self.nodes.get_unchecked(b as usize));
                (ra.has_param || rb.has_param, true, (id, 0))
            },
        };
        self.nodes.push(Node { node: n, plus: pl, succ_of: NONE, canon: NONE, has_param: hp, has_imax: hi });
        self.single.push(NONE);
        id
    }

    pub fn get(&self, l: LevelId) -> LNode {
        self.nodes[l as usize].node
    }

    pub fn mk_list(&mut self, ls: &[LevelId]) -> LevelsId {
        let (lists, pool) = (&self.lists, &self.pool);
        let at = |i: u32| {
            let (o, n) = lists[i as usize];
            &pool[o as usize..(o + n) as usize]
        };
        let same = |i: u32| at(i).len() == ls.len() && at(i).iter().zip(ls).all(|(x, y)| x == y);
        match self.list_table.find(hash_list(ls), same) {
            Ok(id) => id,
            Err(slot) => self.mk_list_new(ls, slot),
        }
    }
    /// A new list at the place `list_table` gave for it: out of line from the search.
    #[inline(never)]
    fn mk_list_new(&mut self, ls: &[LevelId], slot: usize) -> LevelsId {
        let id = self.lists.len() as LevelsId;
        if self.lists.len() >= IDS_MAX {
            crate::heap::limit("too many lists of levels")
        }
        let hp = ls.iter().any(|&l| self.nodes[l as usize].has_param);
        let o = self.pool.len();
        if o + ls.len() > u32::MAX as usize {
            crate::heap::limit("too many levels")
        }
        self.lists.push((o as u32, ls.len() as u32));
        // Eight words behind the used part are always inside `pool`'s allocation: a load of 32 bytes at the start of any
        // list stays in it, and the lanes behind the list's length are masked off wherever they are read.
        if self.pool.capacity() < o + ls.len() + 8 {
            self.pool.reserve(ls.len() + 8);
        }
        self.pool.extend_from_slice(ls);
        self.list_has_param.push(hp);
        self.list_canon.push(NONE);
        if ls.len() == 1 {
            self.single[ls[0] as usize] = id;
        }
        let (lists, pool) = (&self.lists, &self.pool);
        self.list_table.put(slot, id, lists.len(), |i| {
            let (o, n) = lists[i as usize];
            hash_list(&pool[o as usize..(o + n) as usize])
        });
        id
    }

    #[inline(always)]
    pub fn list(&self, l: LevelsId) -> &[LevelId] {
        let (o, n) = self.lists[l as usize];
        &self.pool[o as usize..(o + n) as usize]
    }

    /// Where a list's levels stand and how many they are. The pool only grows, so the place stays right; its address does
    /// not (`mk_list`), so whoever makes levels between two of them reads each with `level_at`.
    #[inline(always)]
    pub fn list_place(&self, l: LevelsId) -> (u32, u32) {
        self.lists[l as usize]
    }
    /// Level i of the pool.
    ///
    /// # Safety
    /// i lies in a place that `list_place` gave.
    #[inline(always)]
    pub unsafe fn level_at(&self, i: u32) -> LevelId {
        debug_assert!((i as usize) < self.pool.len());
        *self.pool.get_unchecked(i as usize)
    }

    #[inline(always)]
    pub fn has_param(&self, l: LevelId) -> bool {
        self.nodes[l as usize].has_param
    }

    #[inline(always)]
    pub fn list_has_param(&self, l: LevelsId) -> bool {
        self.list_has_param[l as usize]
    }

    /// The number of a list of parameter names.
    pub fn params_id(&mut self, ps: &[NameId]) -> u32 {
        if let Some(&i) = self.params_table.get(ps) {
            return i;
        }
        let i = self.params.len() as u32;
        self.params.push(ps.to_vec());
        let own: Vec<LevelId> = ps.iter().map(|&p| self.mk(LNode::Param(p))).collect();
        let own = self.mk_list(&own);
        // a name that stands twice means its first place
        self.own.push(if distinct(ps) { own } else { NONE });
        self.params_table.insert(ps.to_vec(), i);
        i
    }
    pub fn params(&self, up: u32) -> &[NameId] {
        &self.params[up as usize]
    }
    /// The substitution "the parameters of list `up` become the levels `ls`": 0 when that changes nothing. The caller
    /// has checked that both have the same length (condition 13).
    pub fn sub(&mut self, up: u32, ls: LevelsId) -> u32 {
        debug_assert_eq!(self.params[up as usize].len(), self.list(ls).len());
        if ls == 0 {
            return 0;
        } // no parameters
        if let Some(i) = self.sub_memo.get(up, ls) {
            return i;
        }
        let i = self.sub_slow(up, ls);
        self.sub_memo.put(up, ls, i);
        i
    }
    fn sub_slow(&mut self, up: u32, ls: LevelsId) -> u32 {
        let subs = &self.subs;
        let slot = match self.subs_table.find(crc(up as u64, ls as u64), |i| subs[i as usize] == (up, ls)) {
            Ok(i) => return i,
            Err(slot) => slot,
        };
        let same = self.params[up as usize]
            .iter()
            .zip(self.list(ls))
            .all(|(&p, &l)| self.nodes[l as usize].node == LNode::Param(p));
        let i = if same {
            0
        } else {
            // the engine's memo of instantiations packs this number into 26 bits (engine_inst.rs, e_go)
            if self.subs.len() >= IDS_MAX {
                crate::heap::limit("too many level substitutions")
            }
            self.subs.push((up, ls));
            let (i, subs) = (self.subs.len() as u32 - 1, &self.subs);
            self.subs_table.put(slot, i, subs.len(), |i| crc(subs[i as usize].0 as u64, subs[i as usize].1 as u64));
            i
        };
        i
    }
    pub fn sub_parts(&self, s: u32) -> (Vec<NameId>, LevelsId) {
        let (up, ls) = self.subs[s as usize];
        (self.params[up as usize].clone(), ls)
    }
    /// A level, a list, under a substitution.
    #[inline(always)]
    pub fn sub_level(&mut self, l: LevelId, s: u32) -> LevelId {
        if s == 0 || !self.has_param(l) {
            return l;
        }
        if let Some(r) = self.level_memo.get(l, s) {
            return r;
        }
        self.sub_level_slow(l, s)
    }
    /// What the substitution puts for l, the parameter p.
    #[inline(always)]
    fn param_under(&self, l: LevelId, p: NameId, s: u32) -> LevelId {
        let (up, ls) = self.subs[s as usize];
        match self.params[up as usize].iter().position(|&q| q == p).and_then(|i| self.list(ls).get(i)) {
            Some(&x) => x,
            None => missing(l),
        }
    }
    /// What the substitution puts for the parameter level `base` (a `Param` node), by its place in `own[up]`: the
    /// parameters' own levels in their order. Where that says nothing (a name stands twice and `own[up]` is NONE, `ls` is
    /// too short, no such name, or base is a twin of `made`), the search by name does: `param_under`, which ends in
    /// `missing(base)`.
    #[inline(always)]
    fn param_by_own(&self, base: LevelId, p: NameId, s: u32) -> LevelId {
        // s is a substitution id, up a parameter list id, own[up] a list id, ls a list id: all below their lengths
        let (up, ls) = unsafe { *self.subs.get_unchecked(s as usize) };
        let own = unsafe { *self.own.get_unchecked(up as usize) };
        if own != NONE {
            let (o, n) = unsafe { *self.lists.get_unchecked(own as usize) };
            let n = n as usize;
            let pos = if n <= 8 {
                // 32 when it is not there
                lanes(unsafe { eight(self.pool.as_ptr().add(o as usize)) }, all_lanes(base), n).trailing_zeros() as usize
            } else {
                self.list(own).iter().position(|&x| x == base).unwrap_or(n)
            };
            if pos < n {
                let (o_ls, n_ls) = unsafe { *self.lists.get_unchecked(ls as usize) };
                if pos < n_ls as usize {
                    return unsafe { *self.pool.as_ptr().add(o_ls as usize + pos) };
                }
            }
        }
        self.param_under(base, p, s)
    }
    /// l = base + off with base a parameter: its value under s, then up `off` times through `succ_of`; `mk` only where
    /// `succ_of` is NONE. Bottom up, one `Succ` at a time. No memo: for `p + off` the
    /// work is cheaper than asking it.
    #[inline(always)]
    fn up_succ(&mut self, mut x: LevelId, mut k: u32) -> LevelId {
        while k > 0 {
            let nx = unsafe { self.nodes.get_unchecked(x as usize).succ_of };
            x = if nx != NONE { nx } else { self.mk(LNode::Succ(x)) };
            k -= 1;
        }
        x
    }
    #[inline(always)]
    fn sub_param_plus(&mut self, base: LevelId, off: u32, p: NameId, s: u32) -> LevelId {
        let x = self.param_by_own(base, p, s);
        self.up_succ(x, off)
    }
    /// `Max(a, b)` where both sides are parameters plus off: one look at `own[up]` for both, left side first, then one
    /// `mk`. None: a side is not of that kind.
    #[inline(always)]
    fn sub_max_plus(&mut self, a: LevelId, b: LevelId, s: u32) -> Option<LevelId> {
        let (ba, oa) = unsafe { self.nodes.get_unchecked(a as usize).plus };
        let pa = match unsafe { self.nodes.get_unchecked(ba as usize).node } {
            LNode::Param(p) => p,
            _ => return None,
        };
        let (bb, ob) = unsafe { self.nodes.get_unchecked(b as usize).plus };
        let pb = match unsafe { self.nodes.get_unchecked(bb as usize).node } {
            LNode::Param(p) => p,
            _ => return None,
        };
        let (up, ls) = unsafe { *self.subs.get_unchecked(s as usize) };
        let own = unsafe { *self.own.get_unchecked(up as usize) };
        if own != NONE {
            let (o, n) = unsafe { *self.lists.get_unchecked(own as usize) };
            if n <= 8 {
                let (o_ls, n_ls) = unsafe { *self.lists.get_unchecked(ls as usize) };
                let ptr = self.pool.as_ptr();
                let v = unsafe { eight(ptr.add(o as usize)) };
                let posa = lanes(v, all_lanes(ba), n as usize).trailing_zeros();
                let posb = lanes(v, all_lanes(bb), n as usize).trailing_zeros();
                let k = n.min(n_ls);
                if posa < k && posb < k {
                    let (xa, xb) =
                        unsafe { (*ptr.add(o_ls as usize + posa as usize), *ptr.add(o_ls as usize + posb as usize)) };
                    let xa = self.up_succ(xa, oa);
                    let xb = self.up_succ(xb, ob);
                    return Some(self.mk(LNode::Max(xa, xb)));
                }
            }
        }
        // one at a time, the left one first: `param_under` ends in `missing` where a name has no value
        let xa = self.sub_param_plus(ba, oa, pa, s);
        let xb = self.sub_param_plus(bb, ob, pb, s);
        Some(self.mk(LNode::Max(xa, xb)))
    }
    #[inline(never)]
    fn sub_level_slow(&mut self, l: LevelId, s: u32) -> LevelId {
        // `sub_level` has checked that l has a parameter; l and base are level ids below `nodes.len()`
        let (base, off) = unsafe { self.nodes.get_unchecked(l as usize).plus };
        if let LNode::Param(p) = unsafe { self.nodes.get_unchecked(base as usize).node } {
            let r = self.sub_param_plus(base, off, p, s);
            self.level_memo.put(l, s, r);
            return r;
        }
        let mut fuel = 256;
        if let Some(r) = self.sub_go(l, s, &mut fuel) {
            return r;
        }
        // a large level that shares its parts: with a memo that forgets nothing
        let (up, ls) = self.subs[s as usize];
        let ps = std::mem::take(&mut self.params[up as usize]);
        let r = self.subst_all(l, &ps, ls);
        self.params[up as usize] = ps;
        self.level_memo.put(l, s, r);
        r
    }
    /// `subst` with the direct-mapped memo and without an allocation. None: more than `fuel` parts looked at. Callers
    /// (`sub_level_slow`, `sub_side`) have checked that l has a parameter and is not a parameter plus off.
    fn sub_go(&mut self, l: LevelId, s: u32, fuel: &mut u32) -> Option<LevelId> {
        if let Some(r) = self.level_memo.get(l, s) {
            return Some(r);
        }
        if *fuel == 0 {
            return None;
        }
        *fuel -= 1;
        let r = match unsafe { self.nodes.get_unchecked(l as usize).node } {
            LNode::Zero | LNode::Param(_) => l,
            LNode::Succ(a) => {
                let a = self.sub_side(a, s, fuel)?;
                let nx = unsafe { self.nodes.get_unchecked(a as usize).succ_of };
                if nx != NONE { nx } else { self.mk(LNode::Succ(a)) }
            }
            LNode::Max(a, b) => {
                if let Some(r) = self.sub_max_plus(a, b, s) {
                    r
                } else {
                    let a = self.sub_side(a, s, fuel)?;
                    let b = self.sub_side(b, s, fuel)?;
                    self.mk(LNode::Max(a, b))
                }
            }
            LNode::IMax(a, b) => {
                let a = self.sub_side(a, s, fuel)?;
                let b = self.sub_side(b, s, fuel)?;
                self.mk(LNode::IMax(a, b))
            }
        };
        self.level_memo.put(l, s, r);
        Some(r)
    }
    /// One side of a `Max` or `IMax`, or the child of a `Succ`: in place for a parameter plus off (or no parameter),
    /// else `sub_go`.
    #[inline(always)]
    fn sub_side(&mut self, x: LevelId, s: u32, fuel: &mut u32) -> Option<LevelId> {
        if !unsafe { self.nodes.get_unchecked(x as usize).has_param } {
            return Some(x);
        }
        let (base, off) = unsafe { self.nodes.get_unchecked(x as usize).plus };
        if let LNode::Param(p) = unsafe { self.nodes.get_unchecked(base as usize).node } {
            return Some(self.sub_param_plus(base, off, p, s));
        }
        self.sub_go(x, s, fuel)
    }
    #[inline(always)]
    pub fn sub_list(&mut self, l: LevelsId, s: u32) -> LevelsId {
        if s == 0 || !self.list_has_param(l) {
            return l;
        }
        if let Some(r) = self.list_memo.get(l, s) {
            return r;
        }
        self.sub_list_slow(l, s)
    }
    /// The memo of `sub_list` for machine code: `LIST_BITS` says how many entries, `Memo2::at` where one lies.
    #[inline(always)]
    pub fn lists_known(&self) -> *const (u64, u32) {
        self.list_memo.0.as_ptr()
    }
    /// `sub_list` for a list with parameters and s != 0: the memo asked in place.
    #[inline(always)]
    pub fn sub_list_known(&mut self, l: LevelsId, s: u32) -> LevelsId {
        if let Some(r) = self.list_memo.get(l, s) {
            return r;
        }
        self.sub_list_slow(l, s)
    }
    #[inline(never)]
    fn sub_list_slow(&mut self, l: LevelsId, s: u32) -> LevelsId {
        // every number read here was given out by a table: `s` a substitution, `up` and `ls` its parts, `l` a list
        let (up, ls) = unsafe { *self.subs.get_unchecked(s as usize) };
        let own = unsafe { *self.own.get_unchecked(up as usize) };
        let r = if own == NONE { self.sub_list_new(l, s) } else { self.sub_list_own(l, s, ls, own) };
        self.list_memo.put(l, s, r);
        r
    }
    /// `own` lists the levels of the substitution's names, none of them twice: a level of l that is a name of its own
    /// stands there, and at the same place of `ls` stands its value. So no node is read and no name compared; every
    /// other level goes to `sub_level`, where a name without a value ends in `missing`. The levels and the list are made
    /// in the order of `sub_list_new`.
    #[inline(always)]
    fn sub_list_own(&mut self, l: LevelsId, s: u32, ls: LevelsId, own: LevelsId) -> LevelsId {
        let (o_ls, ls_len) = unsafe { *self.lists.get_unchecked(ls as usize) };
        let (o_l, n) = unsafe { *self.lists.get_unchecked(l as usize) };
        let (o_own, names) = unsafe { *self.lists.get_unchecked(own as usize) };
        let (o_ls, ls_len, o_l, n) = (o_ls as usize, ls_len as usize, o_l as usize, n as usize);
        let (o_own, names) = (o_own as usize, names as usize);
        // each name once and in order: what comes out is the substitution's own list
        if own == l && ls_len == names {
            return ls;
        }
        if n.wrapping_sub(1) >= 8 || names > 8 || ls_len < names {
            return self.sub_list_new(l, s);
        }
        let mut p = self.pool.as_ptr();
        let own_v = unsafe { eight(p.add(o_own)) };
        if n == 1 {
            let m = lanes(own_v, unsafe { eight_of(p.add(o_l)) }, names);
            let y = if m != 0 {
                unsafe { *p.add(o_ls + m.trailing_zeros() as usize) }
            } else {
                self.sub_level(unsafe { p.add(o_l).read_volatile() }, s)
            };
            let id = unsafe { *self.single.get_unchecked(y as usize) };
            return if id != NONE { id } else { self.mk_list(&[y]) };
        }
        let mut out = [0u32; 8];
        let mut h = n as u64; // `hash_list` begins with the length
        for i in 0..n {
            let m = lanes(own_v, unsafe { eight_of(p.add(o_l + i)) }, names);
            let y = if m != 0 {
                unsafe { *p.add(o_ls + m.trailing_zeros() as usize) }
            } else {
                let y = self.sub_level(unsafe { p.add(o_l + i).read_volatile() }, s);
                p = self.pool.as_ptr(); // a list may have been made there (the audit asks `leq`), and `pool` moved
                y
            };
            out[i & 7] = y;
            h = crc(h, y as u64);
        }
        let out_v = unsafe { eight(out.as_ptr()) };
        let (lists, pool) = (&self.lists, &self.pool);
        let found = self.list_table.find(h, |i| {
            let (o, len) = unsafe { *lists.get_unchecked(i as usize) };
            len as usize == n && lanes(unsafe { eight(pool.as_ptr().add(o as usize)) }, out_v, n) == (1u32 << n) - 1
        });
        match found {
            Ok(id) => id,
            Err(slot) => self.mk_list_new(&out[..n], slot),
        }
    }
    /// The general way for a list: one level at a time, however many names and levels there are.
    #[inline(never)]
    fn sub_list_new(&mut self, l: LevelsId, s: u32) -> LevelsId {
        let n = self.list(l).len();
        let mut few = [0u32; 8];
        let mut many = vec![0u32; if n > 8 { n } else { 0 }]; // no allocation when it is empty
        for i in 0..n {
            let x = self.list(l)[i];
            let y = if let LNode::Param(p) = self.get(x) { self.param_under(x, p, s) } else { self.sub_level(x, s) };
            if n > 8 {
                many[i] = y
            } else {
                few[i] = y
            }
        }
        self.mk_list(if n > 8 { &many } else { &few[..n] })
    }

    /// Every parameter in `l` is one of `ps`.
    pub fn params_within(&self, l: LevelId, ps: &[NameId]) -> bool {
        if !self.has_param(l) {
            return true;
        }
        let mut seen: HashSet<LevelId> = HashSet::default();
        let mut stack = vec![l];
        while let Some(x) = stack.pop() {
            if !seen.insert(x) {
                continue;
            }
            match self.get(x) {
                LNode::Zero => {}
                LNode::Param(p) => {
                    if !ps.contains(&p) {
                        return false;
                    }
                }
                LNode::Succ(a) => stack.push(a),
                LNode::Max(a, b) | LNode::IMax(a, b) => {
                    stack.push(a);
                    stack.push(b);
                }
            }
        }
        true
    }

    /// Put `ls[i]` for the parameter `ps[i]`; the lengths are equal (the caller checked). No simplification. Other
    /// parameters stay: `leq` splits its cases with this. What a constant's levels are put in with is `subst_all`.
    pub fn subst(&mut self, l: LevelId, ps: &[NameId], ls: LevelsId) -> LevelId {
        if ps.is_empty() || !self.has_param(l) {
            return l;
        }
        let ls_vec = self.list(ls).to_vec();
        let mut memo: HashMap<LevelId, LevelId> = HashMap::default();
        self.subst_go(l, ps, &ls_vec, &mut memo, false)
    }
    /// `subst` for the parameters of a constant: each one in `l` is among `ps`, or there is no answer.
    pub fn subst_all(&mut self, l: LevelId, ps: &[NameId], ls: LevelsId) -> LevelId {
        if !self.has_param(l) {
            return l;
        }
        let ls_vec = self.list(ls).to_vec();
        let mut memo: HashMap<LevelId, LevelId> = HashMap::default();
        self.subst_go(l, ps, &ls_vec, &mut memo, true)
    }

    fn subst_go(
        &mut self,
        l: LevelId,
        ps: &[NameId],
        ls: &[LevelId],
        memo: &mut HashMap<LevelId, LevelId>,
        all: bool,
    ) -> LevelId {
        if !self.has_param(l) {
            return l;
        }
        if let Some(&r) = memo.get(&l) {
            return r;
        }
        crate::tables::deep();
        let r = match self.get(l) {
            LNode::Zero => l,
            LNode::Param(p) => match ps.iter().position(|&q| q == p).and_then(|i| ls.get(i)) {
                Some(&x) => x,
                None if all => missing(l),
                None => l,
            },
            LNode::Succ(a) => {
                let a = self.subst_go(a, ps, ls, memo, all);
                self.mk(LNode::Succ(a))
            }
            LNode::Max(a, b) => {
                let a = self.subst_go(a, ps, ls, memo, all);
                let b = self.subst_go(b, ps, ls, memo, all);
                self.mk(LNode::Max(a, b))
            }
            LNode::IMax(a, b) => {
                let a = self.subst_go(a, ps, ls, memo, all);
                let b = self.subst_go(b, ps, ls, memo, all);
                self.mk(LNode::IMax(a, b))
            }
        };
        memo.insert(l, r);
        r
    }

    /// `subst_all` for a list; without parameters nothing is put in, and who calls has asked for that case.
    pub fn subst_list(&mut self, l: LevelsId, ps: &[NameId], ls: LevelsId) -> LevelsId {
        if l == 0 || ps.is_empty() || !self.list_has_param(l) {
            return l;
        }
        let ls_vec = self.list(ls).to_vec();
        let xs = self.list(l).to_vec();
        let mut memo: HashMap<LevelId, LevelId> = HashMap::default();
        let out: Vec<LevelId> = xs.iter().map(|&x| self.subst_go(x, ps, &ls_vec, &mut memo, true)).collect();
        self.mk_list(&out)
    }

    /// Simplify a level under the decisions we can make now: max with 0, imax with 0 or a surely nonzero
    /// right side, imax with 0 on the left, and equal arguments of max/imax. Semantically equal to `l`.
    fn resolve(&mut self, l: LevelId) -> LevelId {
        if let Some(&r) = self.resolved.get(&l) {
            return r;
        }
        crate::tables::deep();
        let r = match self.get(l) {
            LNode::Zero | LNode::Param(_) => l,
            LNode::Succ(a) => {
                let a = self.resolve(a);
                self.mk(LNode::Succ(a))
            }
            LNode::Max(a, b) => {
                let a = self.resolve(a);
                let b = self.resolve(b);
                if a == 0 {
                    b
                } else if b == 0 || a == b {
                    a
                } else {
                    self.mk(LNode::Max(a, b))
                }
            }
            LNode::IMax(a, b) => {
                let a = self.resolve(a);
                let b = self.resolve(b);
                if b == 0 {
                    0
                } else if a == 0 {
                    b
                } else if a == b {
                    a
                } else if self.is_zero(b) {
                    0
                } else if self.is_never_zero(b) {
                    self.mk(LNode::Max(a, b))
                } else {
                    self.mk(LNode::IMax(a, b))
                }
            }
        };
        self.resolved.insert(l, r);
        r
    }

    /// Find the right side of some imax node in `l`. After `resolve`, every imax left is undecided.
    fn find_imax(&self, l: LevelId) -> Option<LevelId> {
        if !self.nodes[l as usize].has_imax {
            return None;
        }
        let mut seen: HashSet<LevelId> = HashSet::default();
        let mut stack = vec![l];
        while let Some(x) = stack.pop() {
            if !seen.insert(x) {
                continue;
            }
            match self.get(x) {
                LNode::IMax(_, b) => return Some(b),
                LNode::Succ(a) => stack.push(a),
                LNode::Max(a, b) => {
                    stack.push(a);
                    stack.push(b);
                }
                LNode::Zero | LNode::Param(_) => {}
            }
        }
        None
    }

    /// A parameter of `l` that is not under a `succ`. If `l` is undecided (neither surely zero nor surely
    /// nonzero), one exists: otherwise `l` would be closed or at least 1. Each split removes such a parameter
    /// from the unprotected set (p := 0 deletes it, p := succ p puts it under a succ), so the search ends.
    fn first_unprotected_param(&self, l: LevelId) -> Option<NameId> {
        if !self.nodes[l as usize].has_param {
            return None;
        }
        let mut seen: HashSet<LevelId> = HashSet::default();
        let mut stack = vec![l];
        while let Some(x) = stack.pop() {
            if !seen.insert(x) {
                continue;
            }
            match self.get(x) {
                LNode::Param(p) => return Some(p),
                LNode::Zero | LNode::Succ(_) => {}
                LNode::Max(a, b) | LNode::IMax(a, b) => {
                    stack.push(a);
                    stack.push(b);
                }
            }
        }
        None
    }

    /// The atoms of a level with no imax: `p + k` (the maximum k for each p) in `at`, the largest constant as the
    /// answer. `seen` and `stack` are room to work in, `large` takes over from `seen` when a level has many parts.
    fn collect_atoms(&self, l: LevelId, w: &mut Room, right: bool) -> u32 {
        let (at, mut c) = (if right { &mut w.b } else { &mut w.a }, 0);
        at.clear();
        w.seen.clear();
        w.stack.clear();
        let mut large: Option<HashSet<(LevelId, u32)>> = None;
        w.stack.push((l, 0u32));
        while let Some((x, off)) = w.stack.pop() {
            match &mut large {
                Some(set) => {
                    if !set.insert((x, off)) {
                        continue;
                    }
                }
                None => {
                    if w.seen.contains(&(x, off)) {
                        continue;
                    }
                    w.seen.push((x, off));
                    if w.seen.len() > 32 {
                        large = Some(w.seen.iter().copied().collect())
                    }
                }
            }
            match self.get(x) {
                LNode::Zero => c = c.max(off),
                LNode::Param(p) => match at.iter_mut().find(|e| e.0 == p) {
                    Some(e) => e.1 = e.1.max(off),
                    None => at.push((p, off)),
                },
                LNode::Succ(a) => w.stack.push((a, off.saturating_add(1))),
                LNode::Max(a, b) => {
                    w.stack.push((a, off));
                    w.stack.push((b, off));
                }
                LNode::IMax(_, _) => {
                    // Callers only use this on levels with no imax.
                    debug_assert!(false, "imax in collect_atoms");
                }
            }
        }
        c
    }

    /// Compare two levels with no imax: each is a max of atoms `p + k` or constants.
    fn atom_leq(&mut self, a: LevelId, b: LevelId) -> bool {
        let mut w = std::mem::take(&mut self.room);
        let ca = self.collect_atoms(a, &mut w, false);
        let cb = self.collect_atoms(b, &mut w, true);
        let r = w.a.iter().all(|&(p, ka)| w.b.iter().any(|&(q, kb)| q == p && kb >= ka))
            && ca <= w.b.iter().fold(cb, |m, e| m.max(e.1));
        self.room = w;
        r
    }

    /// `a <= b` for every value of the parameters. Complete: see KERNEL.md, "Levels".
    pub fn leq(&mut self, a: LevelId, b: LevelId) -> bool {
        if a == b {
            return true;
        }
        if let Some(&r) = self.leq_cache.get(&(a, b)) {
            return r;
        }
        let r = self.leq_uncached(a, b);
        self.leq_cache.insert((a, b), r);
        r
    }

    fn leq_uncached(&mut self, a: LevelId, b: LevelId) -> bool {
        if a == b {
            return true;
        }
        crate::tables::deep();
        if !self.nodes[a as usize].has_imax && !self.nodes[b as usize].has_imax {
            return self.atom_leq(a, b);
        }
        let a = self.resolve(a);
        let b = self.resolve(b);
        if a == b {
            return true;
        }
        if !self.nodes[a as usize].has_imax && !self.nodes[b as usize].has_imax {
            return self.atom_leq(a, b);
        }
        let y = match self.find_imax(a).or_else(|| self.find_imax(b)) {
            Some(y) => y,
            None => return self.atom_leq(a, b),
        };
        let p = match self.first_unprotected_param(y) {
            Some(p) => p,
            None => return self.atom_leq(a, b),
        };
        let zero_list = self.mk_list(&[0]);
        let a0 = self.subst(a, &[p], zero_list);
        let b0 = self.subst(b, &[p], zero_list);
        if !self.leq(a0, b0) {
            return false;
        }
        let param = self.mk(LNode::Param(p));
        let succ_p = self.mk(LNode::Succ(param));
        let succ_list = self.mk_list(&[succ_p]);
        let a1 = self.subst(a, &[p], succ_list);
        let b1 = self.subst(b, &[p], succ_list);
        self.leq(a1, b1)
    }

    pub fn eq(&mut self, a: LevelId, b: LevelId) -> bool {
        if a == b || self.canon(a) == self.canon(b) {
            return true;
        }
        if let Some(&r) = self.eq_cache.get(&(a, b)) {
            return r;
        }
        let r = self.leq(a, b) && self.leq(b, a);
        self.eq_cache.insert((a, b), r);
        self.eq_cache.insert((b, a), r);
        r
    }

    #[inline(always)]
    fn canon_list(&mut self, l: LevelsId) -> LevelsId {
        let c = self.list_canon[l as usize];
        if c != NONE {
            c
        } else {
            self.canon_list_slow(l)
        }
    }
    #[inline(never)]
    fn canon_list_slow(&mut self, l: LevelsId) -> LevelsId {
        let mut ls = self.list(l).to_vec();
        for x in &mut ls {
            *x = self.canon(*x)
        }
        let r = self.mk_list(&ls);
        self.list_canon[l as usize] = r;
        r
    }
    pub fn eq_lists(&mut self, a: LevelsId, b: LevelsId) -> bool {
        if a == b {
            return true;
        }
        // the same normal forms: equal whatever the parameters are. Different ones say nothing
        if self.canon_list(a) == self.canon_list(b) {
            return true;
        }
        let n = self.list(a).len();
        if n != self.list(b).len() {
            return false;
        }
        for i in 0..n {
            let (x, y) = (self.list(a)[i], self.list(b)[i]);
            if !self.eq(x, y) {
                return false;
            }
        }
        true
    }

    /// `l` is 0 whatever the parameters are.
    #[inline]
    pub fn is_zero(&mut self, l: LevelId) -> bool {
        match self.nodes[l as usize].node {
            LNode::Zero => true,
            // a parameter may be 1, a successor is 1 at least: `leq` would say no after a look into its memo
            LNode::Param(_) | LNode::Succ(_) => false,
            LNode::Max(..) | LNode::IMax(..) => self.leq(l, 0),
        }
    }

    /// `l` is at least 1 whatever the parameters are.
    pub fn is_never_zero(&mut self, l: LevelId) -> bool {
        self.leq(self.one, l)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const U: NameId = 1;
    const V: NameId = 2;
    const W: NameId = 3;

    fn p(lv: &mut Levels, n: NameId) -> LevelId {
        lv.mk(LNode::Param(n))
    }
    fn s(lv: &mut Levels, a: LevelId) -> LevelId {
        lv.mk(LNode::Succ(a))
    }
    fn m(lv: &mut Levels, a: LevelId, b: LevelId) -> LevelId {
        lv.mk(LNode::Max(a, b))
    }
    fn im(lv: &mut Levels, a: LevelId, b: LevelId) -> LevelId {
        lv.mk(LNode::IMax(a, b))
    }
    fn num(lv: &mut Levels, n: u32) -> LevelId {
        let mut x = 0;
        for _ in 0..n {
            x = s(lv, x);
        }
        x
    }

    #[test]
    fn interning_and_lists() {
        let mut lv = Levels::new();
        assert_eq!(lv.get(0), LNode::Zero);
        assert_eq!(lv.mk(LNode::Zero), 0);
        let u = p(&mut lv, U);
        let v = p(&mut lv, V);
        assert_eq!(u, p(&mut lv, U));
        assert_ne!(u, v);
        // mk does not simplify
        let mu0 = m(&mut lv, u, 0);
        assert_ne!(mu0, u);
        assert_eq!(mu0, m(&mut lv, u, 0));
        let muv = m(&mut lv, u, v);
        let mvu = m(&mut lv, v, u);
        assert_ne!(muv, mvu);
        let iuv = im(&mut lv, u, v);
        assert_ne!(iuv, muv);
        // lists
        assert_eq!(lv.mk_list(&[]), 0);
        assert!(lv.list(0).is_empty());
        let l1 = lv.mk_list(&[u, v]);
        assert_eq!(l1, lv.mk_list(&[u, v]));
        assert_eq!(lv.list(l1), &[u, v]);
        let l2 = lv.mk_list(&[v, u]);
        assert_ne!(l1, l2);
        assert!(lv.list_has_param(l1));
        let l0 = lv.mk_list(&[0]);
        assert!(!lv.list_has_param(l0));
    }

    #[test]
    fn has_param_and_params_within() {
        let mut lv = Levels::new();
        let u = p(&mut lv, U);
        let v = p(&mut lv, V);
        let three = num(&mut lv, 3);
        assert!(!lv.has_param(0));
        assert!(!lv.has_param(three));
        assert!(lv.has_param(u));
        let su = s(&mut lv, u);
        assert!(lv.has_param(su));
        let m0u = m(&mut lv, 0, u);
        assert!(lv.has_param(m0u));
        let i0u = im(&mut lv, 0, u);
        assert!(lv.has_param(i0u));
        let muv = m(&mut lv, u, v);
        assert!(lv.has_param(muv));
        assert!(lv.params_within(0, &[]));
        assert!(lv.params_within(u, &[U]));
        assert!(lv.params_within(muv, &[U, V]));
        assert!(!lv.params_within(muv, &[U]));
        assert!(!lv.params_within(u, &[]));
    }

    #[test]
    fn substitution_is_syntactic() {
        let mut lv = Levels::new();
        let u = p(&mut lv, U);
        let v = p(&mut lv, V);
        let one = num(&mut lv, 1);
        let two = num(&mut lv, 2);
        let ls = lv.mk_list(&[one, two]);
        let ltwo = lv.mk_list(&[two]);
        assert_eq!(lv.subst(u, &[U], ltwo), two);
        assert_eq!(lv.subst(v, &[U], ltwo), v);
        // no simplification: max u 0 with u := 0 is max 0 0, not 0
        let mu0 = m(&mut lv, u, 0);
        let lzero = lv.mk_list(&[0]);
        let sub = lv.subst(mu0, &[U], lzero);
        let m00 = m(&mut lv, 0, 0);
        assert_eq!(sub, m00);
        assert_ne!(sub, 0);
        // imax u 0 with u := 1 is imax 1 0, syntactically
        let iu0 = im(&mut lv, u, 0);
        let lone = lv.mk_list(&[one]);
        let sub = lv.subst(iu0, &[U], lone);
        let i10 = im(&mut lv, one, 0);
        assert_eq!(sub, i10);
        assert_ne!(sub, 0);
        // multiple parameters, nested
        let su = s(&mut lv, u);
        let vu = im(&mut lv, v, u);
        let l = m(&mut lv, su, vu);
        let sub = lv.subst(l, &[U, V], ls);
        let sone = s(&mut lv, one);
        let twoone = im(&mut lv, two, one);
        let want = m(&mut lv, sone, twoone);
        assert_eq!(sub, want);
        // lists
        let list = lv.mk_list(&[u, v]);
        let sub = lv.subst_list(list, &[U, V], ls);
        assert_eq!(lv.list(sub), &[one, two]);
        assert_eq!(lv.subst_list(0, &[U], ls), 0);
        let empty = lv.mk_list(&[]);
        assert_eq!(lv.subst_list(list, &[], empty), list);
    }

    #[test]
    fn eq_lists_semantic() {
        let mut lv = Levels::new();
        let u = p(&mut lv, U);
        let v = p(&mut lv, V);
        let muv = m(&mut lv, u, v);
        let mvu = m(&mut lv, v, u);
        let a = lv.mk_list(&[muv, u]);
        let b = lv.mk_list(&[mvu, u]);
        assert!(lv.eq_lists(a, b));
        let c = lv.mk_list(&[muv]);
        assert!(!lv.eq_lists(a, c));
        assert!(lv.eq_lists(a, a));
    }

    #[test]
    fn is_zero_and_is_never_zero() {
        let mut lv = Levels::new();
        let u = p(&mut lv, U);
        let v = p(&mut lv, V);
        let one = num(&mut lv, 1);
        let two = num(&mut lv, 2);
        let mu0 = m(&mut lv, u, 0);
        let iu0 = im(&mut lv, u, 0);
        let i00 = im(&mut lv, 0, 0);
        let i0v = im(&mut lv, 0, v);
        let sv = s(&mut lv, v);
        let iusv = im(&mut lv, u, sv);
        let su = s(&mut lv, u);
        let musv = m(&mut lv, u, sv);
        let iuv = im(&mut lv, u, v);
        let isuv = im(&mut lv, su, v);
        assert!(lv.is_zero(0));
        assert!(!lv.is_zero(one));
        assert!(!lv.is_zero(u));
        assert!(!lv.is_zero(mu0));
        assert!(lv.is_zero(iu0));
        assert!(lv.is_zero(i00));
        assert!(!lv.is_zero(i0v));
        assert!(!lv.is_zero(iusv));
        assert!(!lv.is_never_zero(0));
        assert!(lv.is_never_zero(one));
        assert!(lv.is_never_zero(two));
        assert!(!lv.is_never_zero(u));
        assert!(lv.is_never_zero(su));
        assert!(lv.is_never_zero(musv));
        assert!(!lv.is_never_zero(iuv));
        assert!(lv.is_never_zero(iusv));
        assert!(!lv.is_never_zero(isuv));
        // consistency with the definitions
        for &l in &[0, one, u, v, iuv, iusv] {
            let z = lv.leq(l, 0);
            assert_eq!(lv.is_zero(l), z);
            let nz = lv.leq(one, l);
            assert_eq!(lv.is_never_zero(l), nz);
        }
    }

    #[test]
    fn renovation_level_imax_good() {
        let mut lv = Levels::new();
        let u = p(&mut lv, U);
        let v = p(&mut lv, V);
        let w = p(&mut lv, W);
        let one = num(&mut lv, 1);
        let up1 = s(&mut lv, u);
        let vp1 = s(&mut lv, v);
        let wp1 = s(&mut lv, w);

        // 106: imax u 1 = max u 1
        let a = im(&mut lv, u, one);
        let b = m(&mut lv, u, one);
        assert!(lv.eq(a, b));
        // 107: imax u (v + 1) = max u (v + 1)
        let a = im(&mut lv, u, vp1);
        let b = m(&mut lv, u, vp1);
        assert!(lv.eq(a, b));
        // 108: imax u (max v (w + 1)) = max u (max v (w + 1))
        let r = m(&mut lv, v, wp1);
        let a = im(&mut lv, u, r);
        let b = m(&mut lv, u, r);
        assert!(lv.eq(a, b));
        // 109: imax u v = imax (imax u v) v
        let iuv = im(&mut lv, u, v);
        let a = im(&mut lv, iuv, v);
        assert!(lv.eq(iuv, a));
        // 110: imax u v = imax v (imax u v)
        let a = im(&mut lv, v, iuv);
        assert!(lv.eq(iuv, a));
        // 111: imax (imax u w) w = imax u w
        let iuw = im(&mut lv, u, w);
        let a = im(&mut lv, iuw, w);
        assert!(lv.eq(a, iuw));
        // 112: imax u (imax u v) = imax u v
        let a = im(&mut lv, u, iuv);
        assert!(lv.eq(a, iuv));
        // 113: imax (max u v) w = max (imax u w) (imax v w)
        let muv = m(&mut lv, u, v);
        let a = im(&mut lv, muv, w);
        let iuw = im(&mut lv, u, w);
        let ivw = im(&mut lv, v, w);
        let b = m(&mut lv, iuw, ivw);
        assert!(lv.eq(a, b));
        // 114: imax u (max v w) = max (imax u v) (imax u w)
        let mvw = m(&mut lv, v, w);
        let a = im(&mut lv, u, mvw);
        let iuv = im(&mut lv, u, v);
        let iuw = im(&mut lv, u, w);
        let b = m(&mut lv, iuv, iuw);
        assert!(lv.eq(a, b));
        // 115: imax u (imax v w) = imax (max u v) w
        let ivw = im(&mut lv, v, w);
        let a = im(&mut lv, u, ivw);
        let muv = m(&mut lv, u, v);
        let b = im(&mut lv, muv, w);
        assert!(lv.eq(a, b));
        // 116: imax u v <= max u v (and not equal)
        let iuv = im(&mut lv, u, v);
        let muv = m(&mut lv, u, v);
        assert!(lv.leq(iuv, muv));
        assert!(!lv.leq(muv, iuv));
        assert!(!lv.eq(iuv, muv));
        // 123: max (imax (u + 1) u) 1 = u + 1
        let iu1u = im(&mut lv, up1, u);
        let lhs = m(&mut lv, iu1u, one);
        assert!(lv.eq(lhs, up1));
        // 124: max (imax (u + 1) u) 1 = max (max (imax (u + 1) u) 1) (u + 1)
        let big = m(&mut lv, lhs, up1);
        assert!(lv.eq(lhs, big));
        // 125: max (max (imax (u + 1) u) 1) (u + 1) <= max (imax (u + 1) u) 1
        assert!(lv.leq(big, lhs));
        assert!(lv.leq(lhs, big));
        assert!(lv.eq(big, lhs));
    }

    #[test]
    fn renovation_level_imax_bad() {
        let mut lv = Levels::new();
        let u = p(&mut lv, U);
        let v = p(&mut lv, V);
        let w = p(&mut lv, W);
        let one = num(&mut lv, 1);
        let up1 = s(&mut lv, u);
        let iuv = im(&mut lv, u, v);

        // 117: imax u v = max u v is false
        let muv = m(&mut lv, u, v);
        assert!(!lv.eq(iuv, muv));
        // 118: imax u v = imax v u is false
        let ivu = im(&mut lv, v, u);
        assert!(!lv.eq(iuv, ivu));
        // 119: imax u (imax v w) = imax (imax u v) w is false
        let ivw = im(&mut lv, v, w);
        let a = im(&mut lv, u, ivw);
        let b = im(&mut lv, iuv, w);
        assert!(!lv.eq(a, b));
        // 120: max (imax u v) v = max u v is false
        let a = m(&mut lv, iuv, v);
        let b = m(&mut lv, u, v);
        assert!(!lv.eq(a, b));
        // 121: imax u v = v is false
        assert!(!lv.eq(iuv, v));
        // 122: u <= imax u v is false
        assert!(!lv.leq(u, iuv));
        // 126: imax (u + 1) u = u + 1 is false
        let iu1u = im(&mut lv, up1, u);
        assert!(!lv.eq(iu1u, up1));
        // 127: max (imax (u + 1) u) 1 = u is false
        let a = m(&mut lv, iu1u, one);
        assert!(!lv.eq(a, u));
    }

    #[test]
    fn bugs_level() {
        let mut lv = Levels::new();
        let u = p(&mut lv, U);
        let v = p(&mut lv, V);
        let one = num(&mut lv, 1);
        let zero = 0;

        // bugs/level-imax-as-max: max u v <= imax u v is false; imax u v <= max u v is true
        let muv = m(&mut lv, u, v);
        let iuv = im(&mut lv, u, v);
        assert!(!lv.leq(muv, iuv));
        assert!(lv.leq(iuv, muv));
        assert!(!lv.eq(muv, iuv));

        // bugs/level-imax-leq: leq(imax(u,v)+1, imax(u,v)) is false
        let siuv = s(&mut lv, iuv);
        assert!(!lv.leq(siuv, iuv));
        assert!(lv.leq(iuv, siuv));
        assert!(!lv.eq(siuv, iuv));

        // bugs/level-imax-normalization: imax 0 v and succ (imax 0 v) differ
        let i0v = im(&mut lv, zero, v);
        let si0v = s(&mut lv, i0v);
        assert!(!lv.eq(i0v, si0v));
        assert!(lv.leq(i0v, si0v));
        assert!(!lv.leq(si0v, i0v));
        // imax 0 v = v
        assert!(lv.eq(i0v, v));
        let sv = s(&mut lv, v);
        assert!(lv.eq(si0v, sv));
        // and the concrete values at v = 0
        let i00 = im(&mut lv, 0, 0);
        assert!(lv.is_zero(i00));
        let si00 = s(&mut lv, i00);
        assert!(lv.eq(si00, one));
    }

    #[test]
    fn tutorial_level() {
        let mut lv = Levels::new();
        let u = p(&mut lv, U);
        let v = p(&mut lv, V);
        let w = p(&mut lv, W);
        let zero = 0;
        let one = num(&mut lv, 1);
        let two = num(&mut lv, 2);

        // 015_levelComp1: imax 1 0 = 0
        let i10 = im(&mut lv, one, zero);
        assert!(lv.eq(i10, zero));
        assert!(lv.is_zero(i10));
        // 016_levelComp2: imax 0 1 = 1
        let i01 = im(&mut lv, zero, one);
        assert!(lv.eq(i01, one));
        // 017_levelComp3: imax 2 1 = 2
        let i21 = im(&mut lv, two, one);
        assert!(lv.eq(i21, two));
        // 018_levelParams: substitution of a level parameter
        let ls = lv.mk_list(&[one]);
        assert_eq!(lv.subst(u, &[U], ls), one);
        let su = s(&mut lv, u);
        let l = m(&mut lv, u, su);
        let sub = lv.subst(l, &[U], ls);
        let sone = s(&mut lv, one);
        let want = m(&mut lv, one, sone);
        assert!(lv.eq(sub, want));
        // 020_levelComp4: Sort 0 : Sort 1
        let s0 = s(&mut lv, zero);
        assert!(lv.eq(s0, one));
        // 021_levelComp5: succ u = succ u
        let su = s(&mut lv, u);
        let su2 = s(&mut lv, u);
        assert!(lv.eq(su, su2));
        // 022_imax1: imax 1 0 = 0
        let i10b = im(&mut lv, one, zero);
        assert!(lv.eq(i10b, zero));
        // 023_imax2: imax 2 1 = 2
        let i21b = im(&mut lv, two, one);
        assert!(lv.eq(i21b, two));
        // 024_levelMaxComm: max u v = max v u
        let muv = m(&mut lv, u, v);
        let mvu = m(&mut lv, v, u);
        assert!(lv.eq(muv, mvu));
        // 025_levelMaxAssoc: max (max u v) w = max u (max v w)
        let muv = m(&mut lv, u, v);
        let a = m(&mut lv, muv, w);
        let mvw = m(&mut lv, v, w);
        let b = m(&mut lv, u, mvw);
        assert!(lv.eq(a, b));
        // 026_levelMaxIdem: max u u = u
        let muu = m(&mut lv, u, u);
        assert!(lv.eq(muu, u));
        // 027_levelMaxAbsorb: max u (max u v) = max u v
        let muv = m(&mut lv, u, v);
        let a = m(&mut lv, u, muv);
        assert!(lv.eq(a, muv));
    }

    #[test]
    fn brute_force_leq() {
        // Depth <= 4 over u, v, w: every constant in a level is at most 4. If a <= b fails, there is a
        // counterexample with all parameters in 0..=5: a missing parameter atom p + k needs p > 4 to beat the
        // largest constant of b, and a constant failure already happens with all parameters 0; an imax is
        // decided by whether its right side is 0, and splitting a parameter into 0 and 1 + p is covered by
        // 0..=6. So checking all assignments in 0..=6 is exact here.
        const PARAMS: [NameId; 3] = [U, V, W];
        let mut lv = Levels::new();
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let mut checked = 0u32;
        for _ in 0..20_000 {
            let da = rng.below(5) as u32;
            let db = rng.below(5) as u32;
            let a = gen_level(&mut lv, &mut rng, da, &PARAMS);
            let b = gen_level(&mut lv, &mut rng, db, &PARAMS);
            let got = lv.leq(a, b);
            let mut want = true;
            'assign: for u in 0..=6u32 {
                for v in 0..=6u32 {
                    for w in 0..=6u32 {
                        if eval(&lv, a, u, v, w) > eval(&lv, b, u, v, w) {
                            want = false;
                            break 'assign;
                        }
                    }
                }
            }
            assert_eq!(got, want, "leq mismatch: a={:?} b={:?} got={} want={}", a, b, got, want);
            checked += 1;
        }
        assert_eq!(checked, 20_000);
    }

    /// The substitution with memos and short ways against the plain one, on random levels, lists and parameter lists,
    /// also with a name that stands twice and with lists that name the parameters themselves; and the comparison of
    /// lists against the comparison of their levels.
    #[test]
    fn substitution_by_number_is_the_plain_one() {
        let names: [NameId; 5] = [U, V, W, 4, 5];
        let (mut lv, mut rng) = (Levels::new(), Rng(77));
        let (mut own, mut twice, mut same) = (0, 0, 0);
        for _ in 0..30_000 {
            let n = 1 + rng.below(4) as usize;
            let ps: Vec<NameId> = (0..n).map(|_| names[rng.below(5) as usize]).collect();
            let up = lv.params_id(&ps);
            let (d, k) = (rng.below(4) as u32, 1 + rng.below(4) as usize);
            let to: Vec<LevelId> = (0..n).map(|_| gen_level(&mut lv, &mut rng, d, &names)).collect();
            let from: Vec<LevelId> = if rng.below(4) == 0 {
                ps.iter().map(|&p| lv.mk(LNode::Param(p))).collect()
            } else {
                // A constant substitution must cover every parameter of
                // the source. Its values can still use arbitrary names.
                // Missing names are checked in their own child processes.
                (0..k).map(|_| gen_level(&mut lv, &mut rng, 3, &ps)).collect()
            };
            twice += (0..n).any(|i| ps[..i].contains(&ps[i])) as u32;
            let (ls, l) = (lv.mk_list(&to), lv.mk_list(&from));
            own += (lv.own[up as usize] == l) as u32;
            let s = lv.sub(up, ls);
            let want = lv.subst_list(l, &ps, ls);
            assert_eq!(lv.sub_list(l, s), want);
            for x in from.iter().copied() {
                let want = lv.subst(x, &ps, ls);
                assert_eq!(lv.sub_level(x, s), want);
            }
            let (a, b) = (
                lv.sub_list(l, s),
                if rng.below(2) == 0 {
                    l
                } else {
                    let m: Vec<LevelId> = lv.list(want).to_vec().iter().map(|&x| lv.canon(x)).collect();
                    lv.mk_list(&m)
                },
            );
            let (x, y) = (lv.list(a).to_vec(), lv.list(b).to_vec());
            let each = x.len() == y.len() && x.iter().zip(&y).all(|(&x, &y)| lv.leq(x, y) && lv.leq(y, x));
            assert_eq!(lv.eq_lists(a, b), each);
            same += (each && a != b) as u32;
        }
        assert!(own > 1000 && twice > 1000 && same > 1000, "{own} {twice} {same}");
    }

    /// The short ways of a substitution (`sub_level`, `sub_list`) against the plain ones (`subst`, `subst_list`), number
    /// for number, and without a new level or list made by the plain way: so the short one has made exactly these. Every
    /// parameter of the levels put into has a name in the substitution, as in a file that is accepted; 1 to 9 names,
    /// also twice, 1 to 12 levels in a list, the substitution's own list, and more names than values where no level asks
    /// for the rest. What a missing name does: the next test.
    #[test]
    fn substitution_with_every_name_is_the_plain_one() {
        let all: Vec<NameId> = (1..=9).collect();
        let (mut lv, mut rng) = (Levels::new(), Rng(1223));
        let (mut own, mut twice, mut fewer, mut long, mut known) = (0, 0, 0, 0, 0);
        for _ in 0..60_000 {
            let n = 1 + rng.below(9) as usize;
            let ps: Vec<NameId> = if rng.below(4) == 0 {
                (0..n).map(|_| all[rng.below(9) as usize]).collect()
            } else {
                let mut a = all.clone();
                for i in 0..n {
                    let j = i + rng.below(9 - i as u64) as usize;
                    a.swap(i, j)
                }
                a[..n].to_vec()
            };
            // values for all the names, or only for the first of them
            let given = if rng.below(6) == 0 { 1 + rng.below(n as u64) as usize } else { n };
            let d = rng.below(4) as u32;
            let to: Vec<LevelId> = (0..given).map(|_| gen_level(&mut lv, &mut rng, d, &all)).collect();
            let from: Vec<LevelId> = if given == n && rng.below(4) == 0 {
                ps.iter().map(|&p| lv.mk(LNode::Param(p))).collect()
            } else {
                let deep = rng.below(5) as u32;
                (0..1 + rng.below(12)).map(|_| gen_level(&mut lv, &mut rng, deep, &ps[..given])).collect()
            };
            let (up, ls, l) = (lv.params_id(&ps), lv.mk_list(&to), lv.mk_list(&from));
            twice += (0..n).any(|i| ps[..i].contains(&ps[i])) as u32;
            own += (lv.own[up as usize] == l) as u32;
            fewer += (given < n) as u32;
            long += (from.len() > 8 || n > 8) as u32;
            // `sub` asks for as many values as names; `sub_slow` does not, and a table may hold such a substitution
            let s = lv.sub_slow(up, ls);
            let by_list = rng.below(2) == 0;
            let got: Vec<LevelId> = if by_list { vec![] } else { from.iter().map(|&x| lv.sub_level(x, s)).collect() };
            let list = lv.sub_list(l, s);
            let made = (lv.nodes.len(), lv.lists.len());
            assert_eq!(list, lv.subst_list(l, &ps, ls), "{ps:?} {to:?} {from:?}");
            for (i, &x) in from.iter().enumerate() {
                let want = lv.subst(x, &ps, ls);
                assert_eq!(lv.list(list)[i], want);
                assert!(by_list || got[i] == want);
                assert_eq!(lv.sub_level(x, s), want);
            }
            assert_eq!((lv.nodes.len(), lv.lists.len()), made, "the plain way made a level or a list");
            known += (lv.sub_list(l, s) == list) as u32;
            // the beginnings of the list: lists that differ in their length alone, beside each other in the table
            for k in 1..from.len() * (rng.below(3) == 0) as usize {
                let l = lv.mk_list(&from[..k]);
                let r = lv.sub_list(l, s);
                assert_eq!(lv.list(r), lv.list(list)[..k].to_vec());
                assert_eq!(r, lv.subst_list(l, &ps, ls));
            }
        }
        assert!(own > 2000 && twice > 2000 && fewer > 2000 && long > 2000 && known == 60_000, "{own} {twice} {fewer} {long}");
    }

    /// A parameter that the substitution does not have ends the run with exit 2, on the short way as on the plain one:
    /// each case in a process of its own, which is this very test with the case in its environment.
    #[test]
    fn substitution_without_a_name_is_no_answer() {
        const CASE: &str = "LEVEL_TEST_CASE";
        // the names, how many of them have a value, the levels put into: a parameter is its name, `Some` a successor
        // `Succ(Succ(p))`, a pair `max p (p + 1)`
        #[derive(Clone, Copy)]
        enum X {
            P(NameId),
            S(NameId),
            M(NameId, NameId),
        }
        use X::*;
        let nine: Vec<NameId> = (1..=9).collect();
        let cases: Vec<(Vec<NameId>, usize, Vec<X>)> = vec![
            (vec![U], 1, vec![P(V)]),
            (vec![U, V], 2, vec![P(U), P(W), P(V)]),
            (vec![U], 1, vec![S(V)]),
            (vec![U], 1, vec![P(U), S(V)]),
            (vec![U], 1, vec![M(U, V)]),
            (vec![U], 1, vec![M(V, U)]),
            (vec![U, U], 2, vec![P(V)]),
            (vec![W, 4, W], 3, vec![P(W), P(5)]),
            (vec![U, V], 1, vec![P(V)]),
            (vec![U, V], 1, vec![P(U), P(V)]), // the names themselves, each once and in order
            (vec![U, V], 1, vec![S(V), P(U)]),
            (vec![U, V], 1, vec![M(U, V)]),
            (nine.clone(), 9, vec![P(10)]),
            (nine.clone(), 9, vec![M(9, 10)]),
            (nine[..8].to_vec(), 8, vec![P(8), P(9)]),
            (vec![U], 1, vec![P(U), P(U), P(U), P(U), P(U), P(U), P(U), P(U), P(V)]),
        ];
        let ways = 3; // the plain list, the short list, the short way of each level
        if let Ok(which) = std::env::var(CASE) {
            let which: usize = which.parse().unwrap();
            let (ps, given, xs) = &cases[which / ways];
            let mut lv = Levels::new();
            let from: Vec<LevelId> = xs
                .iter()
                .map(|&x| match x {
                    P(p) => lv.mk(LNode::Param(p)),
                    S(p) => {
                        let a = lv.mk(LNode::Param(p));
                        let a = lv.mk(LNode::Succ(a));
                        lv.mk(LNode::Succ(a))
                    }
                    M(p, q) => {
                        let a = lv.mk(LNode::Param(p));
                        let b = lv.mk(LNode::Param(q));
                        let b = lv.mk(LNode::Succ(b));
                        lv.mk(LNode::Max(a, b))
                    }
                })
                .collect();
            let to = vec![0; *given];
            let (up, ls, l) = (lv.params_id(ps), lv.mk_list(&to), lv.mk_list(&from));
            let s = lv.sub_slow(up, ls);
            match which % ways {
                0 => drop(lv.subst_list(l, ps, ls)),
                1 => drop(lv.sub_list(l, s)),
                _ => from.iter().for_each(|&x| drop(lv.sub_level(x, s))),
            }
            return; // the parent sees that nothing has ended the run
        }
        let me = std::env::current_exe().unwrap();
        for which in 0..cases.len() * ways {
            let out = std::process::Command::new(&me)
                .args(["substitution_without_a_name_is_no_answer", "--nocapture", "--test-threads=1"])
                .env(CASE, which.to_string())
                .output()
                .unwrap();
            let said = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.code() == Some(2) && said.contains("a level parameter that the substitution does not have"),
                "case {}, way {}: {:?} {said}",
                which / ways,
                which % ways,
                out.status
            );
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn gen_level(lv: &mut Levels, rng: &mut Rng, depth: u32, params: &[NameId]) -> LevelId {
        if depth == 0 {
            return if rng.below(4) == 0 {
                0
            } else {
                lv.mk(LNode::Param(params[rng.below(params.len() as u64) as usize]))
            };
        }
        match rng.below(5) {
            0 => 0,
            1 => lv.mk(LNode::Param(params[rng.below(params.len() as u64) as usize])),
            2 => {
                let a = gen_level(lv, rng, depth - 1, params);
                lv.mk(LNode::Succ(a))
            }
            3 => {
                let a = gen_level(lv, rng, depth - 1, params);
                let b = gen_level(lv, rng, depth - 1, params);
                lv.mk(LNode::Max(a, b))
            }
            _ => {
                let a = gen_level(lv, rng, depth - 1, params);
                let b = gen_level(lv, rng, depth - 1, params);
                lv.mk(LNode::IMax(a, b))
            }
        }
    }

    fn eval(lv: &Levels, l: LevelId, u: u32, v: u32, w: u32) -> u32 {
        match lv.get(l) {
            LNode::Zero => 0,
            LNode::Param(p) => match p {
                U => u,
                V => v,
                W => w,
                _ => 0,
            },
            LNode::Succ(a) => eval(lv, a, u, v, w) + 1,
            LNode::Max(a, b) => eval(lv, a, u, v, w).max(eval(lv, b, u, v, w)),
            LNode::IMax(a, b) => {
                let bb = eval(lv, b, u, v, w);
                if bb == 0 {
                    0
                } else {
                    eval(lv, a, u, v, w).max(bb)
                }
            }
        }
    }
}
