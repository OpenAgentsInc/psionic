# 294. Code and math pretraining: execution traces, git histories and formal corpora

> **Status: unimplemented — design draft.** This chapter specifies Psionic's
> specialized code, software-engineering, and mathematical pretraining data
> representations: repository AST/LSP call-graph serialization, git commit-diff
> and pull-request review trajectories, interpreter execution-trace world
> modeling, compiler-diagnostic repair pairs, Lean 4 / formal proof corpora,
> and arXiv LaTeX macro canonicalization. No multi-terabyte code/math corpus
> build is qualified here.

Training a language model solely on final static snapshots of source files
teaches **surface code completion** — it hides *how* an engineer diagnosed a
bug, *why* an edit spanning three files fixed a race condition, and *what* values
variables actually take at runtime! Frontier coding and reasoning base models
acquire agentic debugging and formal deduction **during pretraining and
mid-training** by serializing repository dynamics, runtime execution states, and
formal proof trees directly into token streams.

## 1. Beyond flat files: LSP call-graph and type-definition interleaving

Topological import sorting ([chapter 296](ch296-doremi-regmix-annealing-and-online-batch-selection.md))
puts dependencies before callers within a single repo, but real codebases have
diamond dependencies and cross-module interfaces that exceed a single `8k–32k`
window. Upgrade repo packing with static AST / `tree-sitter` symbol resolution:

1. **Header / signature summary prefix:** Prepend a compact machine-extracted
   `<repo_map>` header listing exported struct layouts, enum variants, and
   function signatures (`name :: (args) -> ret`) of imported sibling modules
   before the implementation files that call them.
2. **Quality & license gates on repositories:**
   - Strictly admit permissive/open licenses (`MIT`, `Apache-2.0`, `BSD`, `ISC`,
     `CC0`, `Unlicense`) verified at repository root + file header level.
   - Reject auto-generated protobuf/minified JS/vendor dumps (`max_line_len > 1000`,
     average line length `> 120`, hex/float array literals `> 40%` of file, or
     AST parse-error density `> 5%`).
   - Deduplicate forks at the **file-AST hash level** so 50,000 unmodified Linux
     kernel or React forks do not dominate gradient updates.

## 2. Git commit-diff, PR review and issue-resolution trajectories

Static snapshots show only working end states; real software engineering is an
iterative **state-transition process** `(broken/old state, issue/intent, diff,
test outcome)`. Mine clean git histories into causal chronological sequences:

```text
<repo name="psionic">
<issue id="1271">Race in 4-slot Engram HtoD staging under concurrent streams</issue>
<file_context path="psionic/platform/engram_cuda.c">
... surrounding 80 lines before commit ...
</file_context>
<commit_msg>Isolate per-slot staging buffers and bind stream event before gather</commit_msg>
<unified_diff>
@@ -142,7 +142,9 @@ ...
</unified_diff>
<review_and_ci status="PASS">All 48 sparse lookup bounds pass under compute-sanitizer</review_and_ci>
```

**Critical filtering rules for git commits (90% of raw commits are noise!):**
- Drop mega-commits (`> 15` touched files or `> 1,500` diff lines — usually
  automated formatting, dependency bumps, or bulk renames).
- Drop uninformative commit messages (`"wip"`, `"fix"`, `"update"`, `"asdf"`
  — require message length `>= 20` chars with nonzero verb/identifier overlap
  against the diff!).
- Format diffs in **multiple edit grammars** (`unified diff`, `SEARCH/REPLACE`
  blocks, and line-anchored edits) during Stage 2 mid-training so downstream
  coding agents (`psionic-code`) emit exact conflict-free patches natively!

## 3. Execution-trace pretraining ("world modeling of code")

Why do standard code LMs hallucinate off-by-one loop bounds or wrong pointer
aliasing? Because text-only pretraining never shows the **intermediate runtime
state** between input and output! **Execution-trace pretraining** (Scratchpad /
SemCoder / NeXT style) instruments sandboxed unit-test runs on curated functions
and interleaves bounded step-by-step state snapshots:

```text
<program lang="coax">
binary_search :: (xs: []i32, target: i32) -> i32 { ... }
</program>
<call>binary_search([2, 5, 8, 12, 16, 23], 16)</call>
<trace>
step 1: lo=0, hi=5, mid=2, xs[mid]=8 < 16 -> lo=3
step 2: lo=3, hi=5, mid=4, xs[mid]=16 == 16 -> return 4
</trace>
<result>4</result>
```

Mix both **forward prediction** (`program + call → trace → result`), **inverse
input synthesis** (`program + target branch/result → call` — teaches symbolic
test generation!), and **compiler/sanitizer repair** (`buggy program + compiler
error / failing trace → fixed diff → passing result`). Cap trace length (`<= 64`
transitions, sampling loop boundaries `iter 0, 1, ..., last`) so long loops
never flood context with repetitive states.

## 4. Mathematical & formal-methods corpus engineering (LaTeX + Lean 4)

Raw arXiv LaTeX sources and web math dumps suffer from fragmented custom macros
(`\newcommand{\R}{\mathbb{R}}`, `\def\eps{\varepsilon}` defined 30 pages earlier
in `preamble.tex`!) — once chunked into `8k` windows without the preamble,
`\R` and `\myop{x}{y}` become **meaningless undefined tokens**!

1. **Deterministic LaTeX macro expansion:** Parse every multi-file `.tex`
   archive's `\input`/`\include` tree in topological order, expand user-defined
   `\newcommand` / `\def` / `\DeclareMathOperator` macros into standard AMS-LaTeX
   primitives (`\mathbb{R}`, `\varepsilon`, `\operatorname{...}`), strip
   commented-out `%` draft paragraphs, and keep theorem environments paired
   contiguously with their `\begin{proof}...\end{proof}` blocks.
2. **Informal ↔ Formal proof pairing (Lean 4 / Isabelle / Coax `#authority`):**
   Interleave natural-language proof steps alongside tactic states
   (`<lean_state> ⊢ ∀ n, ... </lean_state> <tactic> induction n ... </tactic>`)
   verified 100% by the proof kernel. Even a modest `5B–20B`-token slice of
   kernel-verified formal trajectories sharpens logical soundness and invariant
   reasoning across general prose and code!

```jai
CodeMathCorpusRecord :: struct {
    record_kind:       enum u8 { REPO_PACK; GIT_COMMIT_DIFF; EXEC_TRACE; MUTANT_REPAIR; FIM_SPAN; LATEX_EXPANDED; FORMAL_PROOF; };
    ast_parse_ok:      bool;
    macros_expanded:   bool;
    sandbox_verified:  bool;
    license_spdx_id:   u16;    // strictly whitelisted open licenses
    files_in_unit:     u16;
    token_count:       u32;
}
```

## 5. Mutation-seeded counterfactual debugging (`coax mutate` repair triples)

Real git histories under-represent clean, isolated subtle logic bugs (many real
commits bundle feature changes alongside bugfixes). We turn **mutation testing**
([`coax mutate`](foreword.md)) into an inexhaustible
generator of **verified counterfactual debugging trajectories**:

1. Take any curated repository function $P_{\text{clean}}$ with a passing unit or
   property test suite $T(P_{\text{clean}}) == \text{PASS}$.
2. Apply single AST-level semantic mutations $P_{\text{mut}}$ (boundary `<` $\leftrightarrow$
   `<=`, off-by-one loop index, missing overflow guard, swapped struct fields,
   early `return` polarity flip).
3. Run $T(P_{\text{mut}})$ inside a `timeout`-bounded deterministic sandbox:
   - Discard *equivalent* mutants where all tests still pass!
   - Keep **killed** mutants (`non-zero` exit, failed assertion, or ASan/UBSan
     diagnostic $D_{\text{fail}}$), and emit the exact causal repair sequence
     `(<buggy_code P_mut>, <failing_test_and_diagnostic D_fail>, <localization_cot>, <exact_inverse_diff -> P_clean>)`!
   - Every single training example has a **100% mathematically verified root cause
     and minimal ground-truth patch**!

## 6. Fill-in-the-Middle (`FIM`) physics: `PSM` vs. `SPM`, token-healing & repo-FIM

Code editors, refactoring agents, and proof assistants constantly condition on
**both preceding prefix $P$ and following suffix $S$** to synthesize missing middle
spans $M$. By the **FIM-for-free theorem (Bavarian et al.)**, transforming `50%`
of pretraining code documents at the character/AST level into sentinel-delimited
FIM triples incurs **`0.00` degradation on standard left-to-right causal benchmark
loss** while unlocking native bidirectional infilling!

1. **Joint `PSM` + `SPM` Training (`50/50` split within the `50%` FIM budget):**
   - **Prefix-Suffix-Middle (`PSM`):** `<|fim_prefix|>` $P$ `<|fim_suffix|>` $S$ `<|fim_middle|>` $M$ `<|endoftext|>`
   - **Suffix-Prefix-Middle (`SPM`):** `<|fim_prefix|>` `<|fim_suffix|>` $S$ `<|fim_middle|>` $P$ $M$ `<|endoftext|>`
   Notice why `SPM` matters for serving KV-cache latency: because $P$ and $M$ sit
   **contiguously** after `<|fim_middle|>`, an IDE editing consecutively inside a
   file can keep `<|fim_prefix|><|fim_suffix|>S<|fim_middle|>P` KV-cached cleanly
   and append without unnatural token splits between $P$ and $M$!
2. **The BPE Mid-Identifier Split Trap (AST / Line-Aligned Span Sampling):**
   Splitting a file at two *uniformly random byte offsets* frequently slices right
   through the middle of an identifier (`compute_grad|ient_norm`), creating
   bizarre boundary BPE subwords (`compute_grad` + `<|fim_suffix|>` ... `<|fim_middle|>` + `ient_norm`)
   that violate canonical BPE merges! Mix `30%` arbitrary character spans (for
   mid-line cursor completion) with **`70%` AST-node / statement / function-body /
   multi-line spans** snapped cleanly to `\n` or token boundaries, and extend FIM
   to **Repo-Level Cross-File FIM** (placing sibling files + current-file prefix
   before `<|fim_suffix|>` and current-file suffix before `<|fim_middle|>`).

```jai
// Splits a UTF-8 source buffer into clean line-snapped (prefix, middle, suffix)
// byte slices for AST/line-aligned Fill-in-the-Middle (FIM) pretraining without
// mid-UTF8 or pathological BPE mid-identifier fragmentation.
split_line_aligned_fim :: (src: string, u0: f32, u1: f32) -> (prefix: string, middle: string, suffix: string) {
    n := src.count;
    if n == 0 { return "", "", ""; }
    a := int(u0 * f32(n));
    b := int(u1 * f32(n));
    if a > b { tmp := a; a = b; b = tmp; }

    // Snap cut `a` forward to start of next line, cut `b` forward to end of line
    while a < b && src[a] != #char "\n" { a += 1; }
    if a < b && src[a] == #char "\n" { a += 1; }
    while b < n && src[b] != #char "\n" { b += 1; }
    if b < n && src[b] == #char "\n" { b += 1; }

    prefix = slice(src, 0, a);
    middle = slice(src, a, b - a);
    suffix = slice(src, b, n - b);
    return prefix, middle, suffix;
}
```

## Acceptance checks and independent evidence

- **LaTeX macro expansion completeness:** On a 500-paper arXiv fixture with
  nested `\input` files and custom `\newcommand` macros, `>= 99%` of user macros
  expand cleanly to standard LaTeX with zero leaked `%` comment lines and exact
  theorem-to-proof adjacency.
- **Git diff & mutant-repair round-trip verification:** Every emitted `<unified_diff>`
  in the commit-trajectory and mutant-repair pipelines applies cleanly
  (`patch --dry-run` exit `0`) and restores 100% passing sandbox tests.
- **FIM lossless concatenation invariant:** For every `(prefix, middle, suffix)`
  returned by `split_line_aligned_fim`, `concat(prefix, middle, suffix) == src`
  byte-for-byte with zero split UTF-8 codepoints.
- **Execution-trace & formal-kernel gate:** 100% of `<trace>`/`<result>` items
  match deterministic sandbox re-execution bit-for-bit, and `100%` of formal
  proof items typecheck in their pinned proof/compiler kernel.
