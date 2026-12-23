<p align="center"><img src="assets/bee-lean.svg" alt="bee-lean" width="232"></p>

# bee-lean

A checker for Lean 4 kernel exports. It reads a library written out by [lean4export](https://github.com/leanprover/lean4export) and checks every declaration
in it again, from the text alone, by the rules of Lean's kernel. One program in Rust without dependencies, for x86-64
Linux, on one thread, written to use few instructions on large libraries such as Mathlib, which is what the
[Lean Kernel Arena](https://arena.lean-lang.org/) measures. It shares no code with Lean.

**It is not a verified checker.** What speaks for its answers is under [Why to believe an answer](#why-to-believe-an-answer).

## Build and run

```
./build.sh              # needs rustc and a linker (cc); no cargo, no packages, no network
./run FILE              # FILE: an NDJSON export, format 3.1.0 or 3.2.0
tests/run.sh            # the small test files, some seconds
```

On x86-64-v3 systems without ADX, use `BEE_NO_ADX=1 ./build.sh`. This replaces the three ADX multiplication
routines with Rust using 128-bit intermediates. It also disables compiler-generated BMI2 operations for
compatibility with x86 translation. BMI2 is still required for the engine’s handwritten `shrx` instructions.
The default build uses ADX.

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
| `init-prelude` | 4 | accepted | [0.069](results/init-prelude.json) | 0.01 | 212 | 0.2 |
| `init` | 397 | accepted | [6.348](results/init.json) | 1.1 | 868 | 4.8 |
| `std` | 699 | accepted | [11.046](results/std.json) | 1.8 | 1,526 | 8.7 |
| `cslib` | 2,754 | accepted | [43.407](results/cslib.json) | 7.2 | 4,737 | 49.7 |
| `cedar` | 905 | accepted | [14.222](results/cedar.json) | 2.4 | 1,753 | 14.0 |
| `con-leche` | 735 | accepted | [34.221](results/con-leche.json) | 5.7 | 1,757 | 17.2 |
| `reachability` | 19 | accepted | [4.640](results/reachability.json) | 0.8 | 703 | 2.5 |
| `navier-stokes-euler` | 1,560 | accepted | [34.434](results/navier-stokes-euler.json) | 5.7 | 2,992 | 34.6 |
| `mathlib` | 6,745 | accepted | [134.829](results/mathlib.json) | 22.5 | 9,482 | 145.9 |

"Accepted" is the right answer for all of them. The instructions were counted on these sources, built with rustc
1.100.0 and the profile; each number leads to its raw count.
The sources are those of this copy: git's number of `src` is
`3708c0becb166b800d03cc534980a4110e168ec4`.
Memory and wall time come from runs without the counter on the program before its last repair, on a
shared machine that did other work at the same time ([`results/corpora.tsv`](results/corpora.tsv)).

What the profile is worth, and what the arena's compiler (rustc 1.99.1) makes of the program, before the last repair of the program, in billions of instructions:

| Export | rustc 1.100.0, with the profile | rustc 1.100.0, without | rustc 1.99.1, with the profile |
| --- | ---: | ---: | ---: |
| `init` | [6.348](results/before-formatting.init.json) | [6.632](results/before-formatting.r100.none.init.json) | [6.405](results/before-formatting.r99.same.init.json) |
| `std` | [11.046](results/before-formatting.std.json) | [11.496](results/before-formatting.r100.none.std.json) | [11.119](results/before-formatting.r99.same.std.json) |
| `cslib` | [43.409](results/before-formatting.cslib.json) | [44.792](results/before-formatting.r100.none.cslib.json) | [43.643](results/before-formatting.r99.same.cslib.json) |
| `mathlib` | [134.931](results/before-formatting.mathlib.json) | [137.948](results/before-formatting.r100.none.mathlib.json) | [135.660](results/before-formatting.r99.same.mathlib.json) |

**Small tests**, run on these sources: of the arena's 479 small tests 467 have a fixed answer, and
the program gives it on all 467; it declines none. It also gives the right answer on all 719 small test files of our
own. Raw output: [`results/small-tests.tsv`](results/small-tests.tsv).

<!-- numbers: end -->

User-space instructions of all threads, counted by a [DynamoRIO](https://github.com/DynamoRIO/dynamorio) client of ours,
since our machines have no hardware counter; for three other programs it came within 2% of the arena's published counts.
The few constants that only choose between two ways of answering were chosen again on the exports of `Lean` and Lake,
which are no tests of the arena.

## How it works

A type is a pair: a node of the file and an environment that says what the node's variables stand for. To state the
type of an application nothing is built. The file is read front to back, and each declaration is checked when its line
comes:

1. **Reading.** Each expression becomes a 32-byte record with facts about it; common line shapes are read by templates
   that compare every byte, the rest by a strict JSON reader.
2. **Pairs of types.** When the same two nodes of declared types meet for the second time, they are compared once,
   symbolically, and the result is kept as a short program that later checks run.
3. **The walk** compares closures under binders side by side without building them.
4. **The conversion checker** does the rest: unfolding, recursors, projections, eta, proof irrelevance, arithmetic.

Steps 2 and 3 may say "equal" or pass the question on, never "different". Nothing in the file is believed where an
answer depends on it: recursors are derived and compared, native arithmetic runs only after the file's definitions
were checked against Lean's (`src/prelude/ops_data.txt` holds the shapes), and a limit that is hit ends the run
with exit code 2.

## Why to believe an answer

We know of no file that this version accepts and should not. That is a report about a search, not a proof:

- **Conditions.** There are 105 such conditions, written down one by one, for what each shortcut needs to be right. A review
  checked each against the source and names the test that fails when one is broken. It missed two
  places where a limit of the program led to a reject: a power with an exponent above 2^24 was left uncomputed and then called different, so a right file of the arena (`nat-pow-base-zero-one`) was
  rejected; and two numbers of a line had to fit 32 bits. Both are repaired, and every limit was looked at again, by reading and by comparison with Lean's kernel.
- **All of `mathlib` audited.** A second build (`--cfg audit`, see `src/judge.rs`) asks plain rules without
  shortcuts about every "equal" of a shortcut: in 66,113,619 questions, some of them made up by the audit itself, the plain rules contradicted no answer.
  On 749 questions of the file, and on 32,582 of those made up, they reached no answer within their limit; they also
  checked each of the 1,625,614 types and values as a whole (for 296 of these they reached no answer).
- **Wrong files.** 719, of them 490 wrong, small files written against single conditions; 85,144, of them 46,935 wrong,
  declarations with random damage against our plain checker; 3,018, in three builds, pairs of universe levels; and
  inductive types and exports with random damage judged by four other checkers of the arena: 4,038 the same answer,
  39 wrong files declined, and 969 the same answer, 5 declined. A later run of 1,500 damaged exports found one answer
  apart from all four: the arena's own corner case `NPImpTree`, which it gives no expected outcome
  ([lean4#17366](https://github.com/leanprover/lean4/pull/17366) makes it an accept; we accept).
- **Planted errors.** Errors were planted in the source one at a time; where no test noticed, there is now a test, a
  reason, or a line in a list of open places. Two more builds, `tiny` and `narrow`, make tables and fields so small
  that they are full all the time.
- **Right files** beyond the arena's: `Init` of Lean 4.34.1, and `Lean` and Lake of Lean 4.38.0-rc1 are accepted.

The checks above were made with an earlier state of the program. Since then the layout of the source changed (the machine code was compared line by line, and it is the same), and then that repair was made. After it the
small files, 1,500 damaged exports, the exports of the table and the audits of `init` and `cslib` were run again (`cslib` before the part on the two numbers of a line); the audit of `mathlib` was not.

## Limits

- **Processor:** x86-64 with AVX2, BMI2 and ADX. The program asks the processor first and declines if one is missing.
- **Memory:** tables lie in reserved address ranges; where a system forbids that (`ulimit -v`, `vm.overcommit_memory=2`), the program declines.
- **It declines a file** that has unsafe or partial declarations, another format than 3.1.0 or 3.2.0, two rare forms
  of inductive types, or that fills a table: 65,535 binders inside each other, 2^26 names, JSON nested more than 4,096
  deep, more than 1 GB of stack, or a basic operation of its own computed with long numbers until after 1 GB of them.
- **Time:** one question may take 2,000,000,000 steps of the conversion checker; below that nothing ends a run.

## Licence

MIT + NO CLAUDE License (MITNC-1.0, SPDX `LicenseRef-MITNC-1.0`; text from [the-shop/mitnc](https://github.com/the-shop/mitnc)):
see [`LICENSE`](LICENSE). Copyright 2026 ma4ypic4y. What comes from Lean 4 and the
pinned copy of the arena keeps its own licence, Apache-2.0: see [`NOTICE`](NOTICE).
