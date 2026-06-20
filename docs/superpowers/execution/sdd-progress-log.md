# SDD Progress Ledger — chemical-reaction-network

Plan: docs/superpowers/plans/2026-06-18-chemical-reaction-network.md
Branch: feature/implement-plan
Branch base (merge-base with main): 35182ab

Tasks listed complete below are DONE — do not re-dispatch. Resume at first task not marked complete.

## Tasks
- Task 1 (solver.py — relax_ode seam): complete
- Task 2 (crn.py — mass-action engine): complete
- Task 3 (energy.py — energy substrate, replicator flow): complete
- Task 4 (energy.py append — hopfield_net builder): complete
- Task 5 (tasks.py — datasets, separation, verdict): complete
- Task 6 (audit.py — provenance log + purity): complete
- Task 7 (baselines.py — forward, fd_gradient, alignment, offline_fit): complete  [Milestone 0 DONE]
- Task 8 (coupled_learning.py — co-activity contrast): complete
- Task 9 (KEYSTONE — EP == true gradient, hard test): complete  [Milestone 1 DONE — THESIS RESULT]
- Task 10 (autocatalysis.py — reward-modulated bracket): complete  [Milestone 2 DONE]
- Task 11 (experiment.py — driver + verdict table): complete  [Milestone 3 DONE]
- Task 12 (driven.py — driven mass-action comparison): complete  [Milestone 4 DONE — ALL 12 TASKS COMPLETE]

## PERFORMANCE / RISK (tracked — HEADLINE RUN bottleneck)
- Task 7: `offline_fit` via L-BFGS-B with FD Jacobian is SLOW — XOR (n_hidden=4, 17 weights, 4 patterns, maxiter=400) took ~10 min.
- Task 11 CONFIRMED SEVERE: the smoke test at the REDUCED config (epochs=10, offline_maxiter=50, n_hidden=4, both tasks) took **36.8 min** (2211s), dominated by offline_fit FD cost on parity3. The DEFAULT headline run (maxiter=250, epochs=60) would be MULTI-HOUR — impractical as-is.
  HEADLINE MEASUREMENT PLAN (Final Verification, after Task 12): run `python experiment.py` at a TRACTABLE, DOCUMENTED config that still gives a true ceiling (enough maxiter to separate, enough epochs to learn) — NOT to force a verdict, only for tractability. Options: cap offline_maxiter (~80-120) + use_de selectively for the ceiling; reduce epochs if learning has plateaued; OR optimize offline_fit (loosen BDF rtol/atol for the ceiling search, or analytic/cheaper gradient). Run it in the BACKGROUND (detached) and record the verdict table + JSON in the findings doc. Also run the parity-3 representability H-sweep {4,6,8} (Final Verification item).

## FINAL WHOLE-BRANCH REVIEW (opus) — commit range 35182ab..6314856
Verdict: **Ready to merge: YES** (with one measurement-robustness follow-up before the headline run).
All 6 cross-cutting invariants verified (single relax seam; reduction consistency; every-step clipping;
audit purity; sign-via-test; machinery-vs-measurement). Keystone thesis intact, no manufactured PASS,
no edited oracle, Observed/Interpretation clean. No Critical.
- IMPORTANT (measurement-robustness, for Final Verification headline run — NOT a merge blocker):
  experiment.py offline ceiling uses L-BFGS-B from a SINGLE near-zero init; on non-convex parity-3 this
  can under-report ceiling_sep → SPURIOUS representational FORECLOSE (spec §11.3 confidence-breaking event).
  FIX FOR HEADLINE RUN: use_de=True for the parity-3 ceiling, or multi-seed best-of; record which.
- RECs: mark the 2 slow tests @pytest.mark.slow (fast suite stays quick, headline run opt-in); note the
  FD-through-BDF O(n_weights × stiff-solve) scaling limit (~tens of weights) in a findings/commons doc;
  driven alignment rho≈−0.076 is ONE drive point — label as measurement, the spec wants a drive sweep.
All Minor findings below confirmed NON-blocking by the final review.

## AWS HEADLINE RUN (Final Verification, on user direction — uses 03's infra pattern)
- AWS CLI confirmed: account 290318879194 (user claude-debug-temp), region us-east-1, shared bucket
  3body-compute-290318 reachable. Pattern ported from 03-energy-based-ising/infra (read-only ref).
- Built in 05 (write-only-in-05, provenance headers): `headline_study.py` (root), `infra/launch_study.py`,
  `infra/userdata.sh`. Shared resources reused by user authorization: bucket 3body-compute-290318,
  IAM 3body-profile, SG sg-01db2d9932427a00a, key 3body-compute2, AMI AL2023(SSM), c6i.8xlarge (32 vCPU) SPOT.
  05 writes only to S3 prefix `chemical-reaction-network/`.
- headline_study.py: verdict table reusing the REVIEWED experiment._coupled_cell/_auto_cell, but swaps in a
  ROBUST offline ceiling = differential_evolution(workers=-1, polish=False) — fixes the final-review
  spurious-FORECLOSE risk AND parallelizes across all cores. Plus the parity-3 representability H-sweep {4,6,8}.
  Writes headline_results.json (gitignored), nan→null via experiment._json_safe.
- Full integrated suite (all 12 modules incl. slow tests) PASSED: 35 passed in 2715s/45min, exit 0.
- SMOKE caught a real bug: differential_evolution explores the full signed [-8,8] box → BDF step-size underflow
  at extreme interaction energies. FIXED: switched ceiling to MULTI-SEED L-BFGS-B (random restarts, take best)
  with a failure-tolerant objective (relax blow-up → penalty). Re-smoke (trimmed QUICK) GREEN: end-to-end, valid
  JSON, incremental dump (table before gate) works. Hardened: userdata uploads results on ANY exit; watchdog 4h.
- COMMITTED 5e8f7c8 (headline_study.py + infra/launch_study.py + infra/userdata.sh + gitignore). 16 commits ahead of main.
- RUN 1 FAILED: instance i-0a762b47 ran the full 4h watchdog, self-terminated, NO result/log. Root cause:
  separating a hard task drives weights into a STIFF regime where individual relaxations grind for seconds,
  and uncapped L-BFGS-B burns thousands of evals → each ceiling fit was effectively unbounded. Also the EXIT
  trap doesn't fire on the watchdog 'shutdown' kill → no log uploaded (blind). ~$5.50 wasted.
- RUN 2 (user said go bounded, don't worry cost): instance i-0aaf38e15a9847712, on-demand, bounded config:
  per-relaxation SIGALRM wall cap 0.6s (Linux; scipy BDF is pure Python so the signal fires) treats stiff
  blow-ups as penalty; maxfun=4000/seed; loose tol rtol=1e-5 t_max=60; 12 seeds; repr early-exit; 2h watchdog;
  LIVE log+partial-JSON streamed to S3 every 30s. Poller bgb9qmq5j exits at the first XOR-ceiling result
  (litmus: XOR sep>0 = bounding OK, let finish; XOR FORECLOSE = cap too aggressive, abort).
- (prior) RUN 1 details: instance i-0a762b47a3507aa97, c6i.8xlarge, region us-east-1.
  Code synced to s3://3body-compute-290318/chemical-reaction-network/code/ (10 modules, 2026-06-19 18:44).
  Result will appear at s3://3body-compute-290318/chemical-reaction-network/out/headline_results.json (+ run.log).
  Instance self-terminates (4h watchdog). Background poller watches S3+state; on result: download, fold into
  findings doc docs/superpowers/findings/2026-06-18-crn-findings.md, then finishing-a-development-branch.
  If instance terminates with no result → pull run.log from S3 and debug.

## HEADLINE OUTCOME (consolidated, committed b03fb59)
- RUN 2 hit the 2h watchdog inside the parity-3 verdict-table ceiling, BUT incremental dump saved the full XOR table.
- XOR: offline ceiling +1.996 (representable, robust 12-seed multi-start on AWS, ~8min) | coupled-learning LEARNS it
  to the ceiling sep=+1.983 100% physics-local => **PASS** (after fixing eff.lr: η=0.3/β=0.05→diverged; η=0.05/β=0.3 works)
  | autocatalysis ~0 => BOUNDARY (no hidden-layer credit assignment; expected weakest, spec §11.2).
- parity-3: BLOCKED at the substrate's NUMERICAL limit — coupled-learning training trips the steady-state gate
  (relax non-convergence, residual 4.06e-5>1e-5) at the required weights; offline ceiling intractable (~1.5h/seed,
  stiff). Documented confidence-breaking boundary on Rung 0 (escape: grow capacity/loosen tol, or driven net Rung 1).
- Findings doc finalized: docs/superpowers/findings/2026-06-18-crn-findings.md (Observed O1-O8 / Interpretation I1-I5).
- lr defaults corrected in experiment.py + headline_study.py (η=0.05/β=0.3/250ep). AWS cost ~2 runs (~$10).
- THESIS RESULT (keystone) stands regardless: EP rigorous on the gradient-flow energy substrate, rho=1.000.
- NEXT (if resumed): parity-3 deep-dive (raise relax t_max/loosen residual_tol for stiff weights; grow H); then
  finishing-a-development-branch (18 commits on feature/implement-plan, whole-branch review = ready to merge).

## PARITY-3 DEEP-DIVE (2026-06-20, post-merge, on main)
- Diagnosed the parity-3 relaxation failure: NOT large-weight stiffness (generic |w| up to ±8 converge fine at
  t_max=400, ~0.1s). It's a SPECIFIC marginal transient — reproduced at epoch 152, |w|max=0.72, where 1/8 patterns
  needs a longer horizon to settle below the 1e-5 gate (residual 4.06e-5). Fix probe: t_max=2000 → 8/8 converge at
  ~free cost (0.47s vs 0.43s; BDF strides through steady regions). Loosening residual_tol also works but t_max keeps
  the rigorous gate intact — chose that.
- FIX: solver.py relax_ode default t_max 400→2000 (comment + findings ref). Fast suite (incl. keystone) 30 passed, no regression.
- RESULT: parity-3 PASS! coupled-learning at H=4 (smallest tried) → final_sep=+1.935, err=0.003, 100% physics-local
  (410s, 500 epochs). Grokking-like DELAYED TRANSITION: flat/negative through ~ep200, then sharp jump at ~ep225
  (sep −2.3→+1.84, err 1.0→0.02). So parity-3 = PASS at physics-local — the chemistry escapes the parity wall.
  No offline ceiling needed (the physics-local learner reaching separation IS the constructive proof).
- autocatalysis parity-3 (η=0.05 chem): does NOT learn — err rose 1.1→2.0, sep→0, then BDF blow-up ~ep100 = BOUNDARY
  (un-aligned 3-factor updates are numerically unstable; contrast with coupled-learning's well-behaved gradient).
- FINAL TABLE: XOR {offline +1.996 / coupled PASS +1.983 / auto BOUNDARY}; parity-3 {coupled PASS +1.935 / auto BOUNDARY}.
  Both tasks PASS at physics-local; both BOUNDARY at co-located. Keystone (thesis) stands.
- Findings doc updated (O8 fix, O9 parity-3 PASS, I4b/I4c). README + CLAUDE.md updated. COMMIT/PUSH: solver.py t_max
  400→2000 + findings + README + CLAUDE + parity3 data. (fast suite incl keystone 30 passed, no regression.)

## Minor findings (for final whole-branch review triage)
- Task 1 solver.py: `relax_ode` has no function-level docstring (module docstring only).
- Task 1 solver.py: optional `jac=` path is untested (no test exercises the Jacobian wrapper).
- Task 1 tests/test_solver.py: non-steady test can pass via either BDF-failure or residual-gate; a system BDF solves to a non-steady state would isolate the gate specifically.
- Task 2 crn.py: `conservation_laws` returns scipy `null_space` orthonormal basis (not integer moiety counts); downstream comparisons need the same normalize-by-first-coeff idiom. Worth a return-contract comment.
- Task 3 tests/test_energy.py: dead local `rhs = energy_rhs(net, w)` (line ~140) and dead param `w_val=0.5` in `_two_unit_net` — both verbatim from plan; harmless, could be removed.
- Task 3 energy.py: `nudge` callable contract (Callable[[x],force]) is only in the docstring; a type hint/comment would prevent a downstream mismatch in coupled_learning.py.
- Task 5 tests/test_tasks.py: no test for `separation` empty-class guard (returns 0.0); `test_separation_extremes` checks sign only, not the computed value; semicolon multi-statement lines (brief-verbatim).

## Log
- Task 1: complete (commits 35182ab..85bf6fc; review clean/Approved; one Important code-quality fix applied: residual evaluated at t_max — commit 85bf6fc)
- Task 2: complete (commits 85bf6fc..45588ab; review Approved; one Important fix applied: added reaction_fluxes alias test — commit 45588ab)
- Task 3: complete (commit 19999d6; review Approved, full analytic verification of the gradient-flow math, no Critical/Important; trailer verified; 12/12 suite)
- Task 4: complete (commit 5145dcc; review Approved, full topology trace verified — 13 weights, exact feedforward edges, real null-anchor test; only Minor (brief-verbatim) findings; 13/13 suite)
- Task 5: complete (commit 2ce6d01; review Approved; all 4 verdict branches traced correct incl. loosened→no-PASS invariant; 18/18 suite). DESIGN NOTE (not a defect): `verdict` AMBIGUOUS arm gates on rule_ok, so a loosened run that still fails the noise floor → BOUNDARY (defensible; loosening still recorded in the returned dict). Plan-authoritative; left as-is.
- Task 6: complete (commit fbbc22c; review Approved clean, no findings; 21/21 suite)
- Task 12: complete (commit 6314856; review Approved — catalytic reactions non-consuming, trainable excludes degradation/annihilation, pure PHYSICS_LOCAL audit, clip on trainable only, null anchor by dp/dm symmetry; 3/3 driven, 30/30 fast-suite). KEY COMPARISON RESULT: driven-net flux-contrast EP alignment rho=−0.076 (sign_match=0.779) — a HEURISTIC with no gradient alignment, vs energy substrate's rho=1.000. The energy-vs-driven contrast (gradient flow ⇒ EP rigorous; driven ⇒ EP heuristic) is demonstrated. ⚠️ resolved: DLayout has no `input_clamp` field but nothing accesses it (driven net standalone; experiment.py uses energy net) — matches brief code. Minor (triage): dead `task_error` import in fd_gradient_driven (brief-verbatim).
- Task 11: complete (commits d03c029..e2627f6; review Approved — correct key structure, shared net/w0 per task, correct audit-provenance routing per rule, −fd_gradient alignment, no fudging; smoke test GREEN 1 passed in 2211s/37min). Fix applied (e2627f6): JSON-safe output nan→null at write boundary + fast unit test + comment documenting autocatalysis verdict dummies (by-design: autocatalysis judged on separation+audit, not alignment; reports nan honestly). Original implementer subagent died mid-run (backgrounded slow test); controller verified verbatim fidelity, ran smoke test, committed.
- Task 10: complete (commit d03c029; review Approved — corrected comparator pooling (P=out⁺+tgt⁻, M=out⁻+tgt⁺) verified by trace, audit purity CO_LOCATED/HALF_CO_LOCATED clean; 3/3 task, 27/27 fast-suite). Minor (triage): CRN rebuilt per chemical_error call (perf); deferred mass_action_rhs import (brief-verbatim); no unit test for cpu_error (brief-verbatim).
- Task 9: complete (commit 3fc43eb; KEYSTONE PASSED & reviewer-confirmed earned-not-manufactured). First run anti-aligned (rho≈−1, sign_match=0 at every β) → FD-justified contrast sign flip (cn−cf)→(cf−cn) in coupled_learning.py (pre-registered Task 8 fix; no thresholds loosened; only logic change to that file). FINAL: regression @β=0.02 rho=1.000 sign_match=1.000; parity-3 rho 0.953→0.9996, sign_match=1.000. EP rigor on gradient-flow substrate CONFIRMED. Finding doc: docs/superpowers/findings/2026-06-18-keystone-alignment.md (Observed/Interpretation separated). Both reviewer ⚠️ resolved: Task 9 diff touched only 3 files (test, coupled_learning.py, finding) — baselines.py/fd_gradient untouched, green from T7. Minor (triage): keystone test uses in-function imports (brief-verbatim); finding doc could give exact repro call signatures.
- Task 8: complete (commit 1ace3ef; review Approved — audit purity 100% PHYSICS_LOCAL structurally enforced, nudge direction correct, full-batch contrast; 2/2 task, fast-suite pristine). Minor (triage): intentional unused `free_out` param could use a comment; test upper-bound tolerance asymmetric.
- Task 7: complete (commit 3e9147c; review Approved — fd_gradient oracle formula-correct, bounds+audit wired; 24/24 suite; XOR separated as-written sep=1.620). WATCH for Task 9: `sign_match` = mean(sign(a)==sign(b)) is noisy when grad components are ~0 (sign(0)==sign(0) True; 0 vs + counted mismatch). If keystone alignment looks noisy, consider masking near-zero components — but leave plan code unless Task 9 needs it. Minor (final triage): offline_fit OFFLINE audit-record branch untested at unit level (covered transitively by Task 11); DE polish escapes maxiter.
