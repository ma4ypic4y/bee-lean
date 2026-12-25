<p align="center"><img src="assets/bee-lean.svg" alt="bee-lean" width="232"></p>

# bee-lean

A checker for Lean 4 kernel exports. It reads a library written out by [lean4export](https://github.com/leanprover/lean4export) and checks every declaration
in it again, from the text alone, by the rules of Lean's kernel. One program in Rust without dependencies, its hottest
loops in assembly inside the Rust source, for x86-64 Linux, on one thread, written to use few instructions on large
libraries such as Mathlib, which is what the [Lean Kernel Arena](https://arena.lean-lang.org/) measures. It shares no code
with Lean's kernel.

**It is not a verified checker.** What speaks for its answers is under [Why to believe an answer](#why-to-believe-an-answer).

## Build and run

```
./build.sh              # needs rustc and a linker (cc); no cargo, no packages, no network
./run FILE              # FILE: an NDJSON export, format 3.1.0 or 3.2.0
tests/run.sh            # the small test files, some seconds
```

| Exit code | Meaning |
| ---: | --- |
| 0 | accepted: every declaration was checked, and the whole file was read |
| 1 | rejected: something in the file is wrong; the reason is on standard error |
| 2 | declined: a limit was hit, the file holds something the program does not know, the processor lacks an instruction it needs, or the program found an error of its own |

"Accepted" is relative to the axioms the file declares: any axiom with a well-formed type is accepted.

**The profile.** `pgo.profdata` tells the compiler which parts run often; it changes the speed only. It was
trained on two exports made with lean4export from Lean 4.38.0-rc1 itself, of the module `Lean` and of Lake, recording
only declarations whose name no test file of the arena declares: at most 19,214 of 223,497 in `Lean` and 7,807 of
139,001 in Lake. A compiler that cannot use it builds without it.

## Results

Our counts, **not the arena's**. The arena shows time as instructions divided by 6,000,000,000 a second.

<!-- numbers: begin (written by a script, do not edit) -->

| Export | File, MB | Answer | Instructions, billions | The arena's time column, s | Peak memory, MiB | Wall time, s |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `init-prelude` | 4 | accepted | – | – | 136 | 0.1 |
| `init` | 397 | accepted | [4.447](results/init.json) | 0.7 | 1,029 | 4.3 |
| `std` | 699 | accepted | [7.280](results/std.json) | 1.2 | 1,767 | 7.3 |
| `cslib` | 2,754 | accepted | [26.290](results/cslib.json) | 4.4 | 5,484 | 41.9 |
| `cedar` | 905 | accepted | – | – | 2,172 | 14.9 |
| `con-leche` | 735 | accepted | – | – | 2,168 | 18.2 |
| `reachability` | 19 | accepted | – | – | 710 | 1.9 |
| `navier-stokes-euler` | 1,560 | accepted | – | – | 3,363 | 28.6 |
| `mathlib` | 6,745 | accepted | [73.963](results/mathlib.json) | 12.3 | 11,162 | 91.6 |

"Accepted" is the right answer for all of them. The instructions were counted on these sources, built with rustc
1.99.1 and the profile; each number leads to its raw count. A dash: not counted at this commit.
The sources are those of this copy: git's number of `src` is
`c6336ce7346449cbef82fbb0fedec5aadea3eeae`.
14 comments have other words here than in the sources that were counted (git's number `6782f5feaee0aaed665859f5cc1cf0524c9d256c`); the program is the same, byte for byte.
Memory and wall time come from runs without the counter, on a shared machine that did other work at the same time
([`results/corpora.tsv`](results/corpora.tsv)).

What the profile is worth, on these sources, in billions of instructions:

| Export | rustc 1.99.1, with the profile | rustc 1.99.1, without | rustc 1.100.0, with the profile |
| --- | ---: | ---: | ---: |
| `init` | [4.447](results/init.json) | [4.551](results/r99.none.init.json) | [4.453](results/r100.same.init.json) |
| `std` | [7.280](results/std.json) | [7.421](results/r99.none.std.json) | [7.289](results/r100.same.std.json) |
| `cslib` | [26.290](results/cslib.json) | [26.701](results/r99.none.cslib.json) | [26.313](results/r100.same.cslib.json) |
| `mathlib` | [73.963](results/mathlib.json) | [74.693](results/r99.none.mathlib.json) | [74.010](results/r100.same.mathlib.json) |

**The arena's tests**, all 514 of its build of 2026-12-24 22:16 UTC, run on these sources: 502
have a fixed answer, and the program gives it on 501, 268 accepted and 233 rejected. It declines one,
`bugs/bvar-index-overflow`, a wrong file with more binders inside each other than the program takes. On the other 12
the arena allows either answer: 2 accepted, 10 rejected. Each test:
[`results/arena-tests.tsv`](results/arena-tests.tsv).

**Small tests of our own**, run on these sources: the right answer on all 1,824. Raw output:
[`results/small-tests.tsv`](results/small-tests.tsv).

<!-- numbers: end -->

User-space instructions of all threads, counted by a [DynamoRIO](https://github.com/DynamoRIO/dynamorio) client of ours,
since our machines have no hardware counter; for three other programs it came within 2% of the arena's published counts.
The constants that only choose between two ways of answering were chosen on the exports of `Lean` and Lake, which are no
tests of the arena.

## How it works

A type is a pair: a node of the file and an environment that says what the node's variables stand for. To state the
type of an application nothing is built. The file is read front to back, and each declaration is checked when its line
comes:

1. **Reading.** Each expression becomes a 32-byte record with facts about it; common line shapes are read by templates
   that compare every byte, the rest by a strict JSON reader.
2. **Pairs of types.** When the same two nodes of declared types meet for the second time, they are compared once,
   symbolically, and the result is kept as a short program that later checks run.
3. **The walk** checks each expression once and compares types side by side, under binders, without building them.
   Expressions that are one tree but for their variables carry one number. A term that is an earlier one with other
   variables, of the same types, and of the same values where the earlier ones had any, is not checked again: the earlier
   check holds for it, step by step.
4. **The conversion checker** does the rest: unfolding, recursors, projections, eta, proof irrelevance, arithmetic.

Steps 2 and 3 may say "equal" or pass the question on, never "different". Nothing in the file is believed where an
answer depends on it: recursors are derived and compared by the rules of equality, native arithmetic runs only after the
file's definitions were checked against Lean's (`src/prelude/ops_data.txt` holds the shapes), and a limit that is hit
ends the run with exit code 2.

## Why to believe an answer

We know of no file with a false statement that this version accepts. We do know files that Lean's kernel refuses and this
version accepts; every statement in them is true:

- a recursor that is equal to the one Lean derives, but written in other words;
- in the older format 3.1.0, two uses of a recursor on two proofs of the same proposition, where the recursor gives data:
  this program finds them equal, and Lean 4.36 does not get there;
- statements in which Lean meets a number that it refuses to compute because it is too long, at a place where this program
  does not see that Lean would need it. A second look, in Lean's order, ends such a file with exit code 2 when it meets the
  number within 100 steps. That is not always: 34 definitions one behind the other are too many, and in one form 28 are.
  Nor does it see a number built of small literals alone (`2^(2^(2^5))`), wherever it stands, also in a field of a structure
  or in the argument that a recursor takes apart beside a variable; one that stands only in the type of an axiom,
  of an earlier theorem or of a hypothesis, one below a variable in an argument marked `eagerReduce`, one behind arithmetic so
  long that the look does not repeat it, one in a part
  of a structure that the compared projection does not read, or, where a step makes both sides the same, one behind a second recursor or a
  second projection. And no look begins once those of a file have done the work that they may do, while the conversion
  checker holds 49.8 million nodes or more, where more than half of the stack is in use, where fewer than 200 of the
  65,534 numbers for open variables are left, or where the two terms take more than 4,096 steps to write out; and a look
  that has made 65,536 nodes ends without a word.

The exports in the table are none of these: Lean accepts them. All this is a report about a search, not a proof:

- **Conditions.** There are 198 such conditions, written down one by one, for what each shortcut needs to be right. Each was
  checked against the source by somebody who had not written the code, and names the test that fails when it is broken, or
  says that reading alone holds it. A review from the documents alone asked 16 questions: 13 of them changed the program,
  its audit or its tests.
- **All of `mathlib` audited.** A second build (`--cfg audit`, see `src/judge.rs`) asks plain rules without
  shortcuts about every "equal" of a shortcut: in 73,282,480 questions, some of them made up by the
  audit itself, the plain rules contradicted no answer. On 948 questions of the file, and on 101,747 of those made up,
  they reached no answer within their limit; they also checked each of the 1,644,011 types and values as a whole (for
  294 of these they reached no answer).
- **Every copy looked at.** A third build (`--cfg alike_judge`) went through both terms and both contexts, side by side,
  wherever it did not check a term of `mathlib` again because it is a copy: 7,738,758 times, none wrong. It takes
  small terms for copies too, which the program that ships checks again, so this is more than the program itself leaves out.
- **Machine code.** 25 routines, 5,902 lines, are written by hand in assembly. In the audit of `mathlib` the plain version in Rust
  ran beside them for the check of an application, the comparison of closures, the question whether a pair was asked
  before, the programs for pairs of types and the substitution, and the plain rules were asked about each "equal" of the
  conversion checker's. The rest has comparisons of its own, among them: both readers write the same tables for
  `mathlib`, byte for byte, and the long numbers agree with Python's on 70,126 made-up operations.
- **Wrong files.** 1,824, of them 1,068 wrong, small files written against single conditions; 3,753,944, of them 2,076,042 wrong,
  declarations with random damage against our plain checker; 9,054, in each of four builds, pairs of universe levels; and
  inductive types and exports with random damage judged by four other checkers of the arena: 4,031 the same answer,
  46 wrong files declined, and 1,451 the same answer, 4 declined. Lean itself was asked about 3,943 inductive
  types with random damage inside them that this program accepts, and refused none but for a recursor in other words, as above.
- **Planted errors.** Errors were planted in the source one at a time; where no test noticed, there is now a test, a
  reason, or a line in a list of open places. Two more builds, `tiny` and `narrow`, make tables and fields so small
  that they are full all the time.
- **Right files** beyond the arena's: `Init` of Lean 4.34.1, and `Lean` and Lake of Lean 4.38.0-rc1 are accepted.

All that is counted here was run on these sources.

## Limits

- **Processor:** x86-64 with AVX2, BMI2 and ADX. The program asks the processor first and declines if one is missing.
- **Memory:** tables lie in reserved address ranges, 146.5 GB of them; where a system forbids that (`ulimit -v`, `vm.overcommit_memory=2`), the
  program declines. Each table has a page behind it that nobody may touch, so a step past an end stops the program.
- **It declines a file** that has unsafe or partial declarations, another format than 3.1.0 or 3.2.0, a number that Lean
  refuses to compute (a result of more than 2^24 words, which is 128 MB, or an exponent or a shift of 2^32 and more), or
  that fills a table: 65,535 binders inside each other, 2^26 names, JSON nested more than 4,096 deep, more than 3 GB of
  stack, or a basic operation of its own computed with long numbers until after 1 GB of them.
- **Files that Lean accepts and this program does not**, as far as we know:
  - Declined, and Lean's exporter writes such a file when the source says so: an `Eq` declared otherwise than in Lean's
    library, in a file with quotients; an inductive type with an annotation (`mdata`) inside or in front of it in the
    file, which only an export with `--export-mdata` has.
  - Declined, and real exports have it: a file that declares one of the names Lean's kernel goes by (`Nat.add`,
    `Nat.succ`, `Bool.true`, `optParam` ..) otherwise than the versions of Lean's library that we hold the terms of, and
    speaks of it, even where nothing it says depends on the difference. Exports of Lean 4.30 to 4.38 are accepted, as far as
    asked (not 4.31 and 4.37). Small exports of 4.29.1 may be declined: 11 of the 30 that we asked, those that use
    `Nat.mod`, `Nat.gcd` and the like; release 1.1.0 accepted all 30. Older versions were not asked: probably the same.
  - Declined, and no export we hold has it: an inductive type in whose text one term stands twice with two names for the
    same binder, or one `let` both as `let` and as `have`, where Lean's answer depends on it; an inductive type with a
    parameter that shows only when its type is reduced; `Quot.ind` in front of `Quot.lift`; a constant with the name of a constructor or recursor that Lean makes for a nested type
    (`_nested.List_1.nil`), where Lean's answer depends on the order in which it takes the declarations; some statements
    with a variable beside a power whose exponent is 2^24 or more, which end as "too deep"; a recursor that counts
    4,500,000 successors or more below an arithmetic operation, "too deep" as well (Lean gives up at 5,000,000); some
    statements about a function whose type hides behind a number that is too long, though Lean gets by without the
    number (two of 862 random ones); a number with a zero in front, or `-0`.
  - Rejected, though Lean accepts it, and not written by the exporter: an inductive block without one of its recursors,
    or whose lists of types or constructors are in another order than the block, or with a recursor marked unsafe; a
    declaration that stands in front of one it uses; a file whose first line says format 3.1.0 and whose text is 3.2.0's; a file
    with a literal whose `Nat` or `String` is not Lean's (its constructors in another order, an axiom, or only a universe written
    in other words, `Sort (max 1 1)`); in format 3.1.0 a
    projection out of a type with an index.
- **Time:** one question may take 2,000,000,000 steps of the conversion checker; no clock ends a run.

## Licence

MIT + NO CLAUDE License (MITNC-1.0, SPDX `LicenseRef-MITNC-1.0`; text from [the-shop/mitnc](https://github.com/the-shop/mitnc)):
see [`LICENSE`](LICENSE). Copyright 2026 ma4ypic4y. What comes from Lean 4 and the
pinned copy of the arena keeps its own licence, Apache-2.0: see [`NOTICE`](NOTICE).
