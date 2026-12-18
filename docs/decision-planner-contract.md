# Decision planner: draft report contract

**Status:** draft for review  
**Scope:** pre-execution planning and reporting; no job submission or automatic execution.

## Purpose

The planner compares candidate quantum routes using qregime estimates and, later,
results imported from other tools. It explains which constraints each route meets,
which assumptions affect the result, and what evidence supports each
recommendation. The user chooses and runs the selected route in the relevant
tool or provider.

The first version starts from an existing OpenQASM 2 circuit. CPU and GPU may be
reported as resources for stages supporting a quantum route, such as classical
optimization, preprocessing, or simulation. They are not classical algorithm
recommendations in this version. A classical comparison can be added separately
later.

## Existing behavior

The current API already profiles a circuit, recommends circuit techniques, and
compares QEM, partial QEC, and FTQC using qregime's own models. Research scripts
compare selected estimates with external tools, but those scripts are not
runtime adapters and their outputs are not yet normalized into the decision
report.

## Report structure

The report should be JSON-serializable and versioned. The fields below describe
the concepts the first implementation needs; they are not yet a stable public
schema.

The first draft is captured in [`decision-plan-0.1.schema.json`](decision-plan-0.1.schema.json)
with an illustrative report in [`decision-plan-0.1.example.json`](decision-plan-0.1.example.json).
The example values are synthetic and must not be used to choose or execute a
real workload.

### Input and constraints

- Circuit identity: content digest and format; avoid relying on a local path as
  an identity.
- Hardware profile and noise model used for each estimate.
- User constraints, such as reliability target, physical-qubit limit, runtime
  limit, or cost limit. Keep unspecified constraints absent rather than
  inventing defaults in the report.

### Candidate route

Each route represents a way to carry out the quantum workload, not a job to
execute. It contains:

- route identifier and status: `feasible`, `infeasible`, or `unknown`;
- ordered stages and their resource class (`cpu`, `gpu`, `simulator`, or `qpu`);
- tool/method that produced each estimate;
- estimates as named metrics with units, value or range, source, and assumptions;
- constraints checked and the reason each passed, failed, or could not be
  checked;
- unknown or missing inputs that could change the result.

Do not reduce unlike metrics to one opaque score. Use explicit user constraints
to remove infeasible routes. When several routes remain, present the relevant
tradeoffs or Pareto frontier. Show a break-even point only when the inputs and
metric definitions are comparable.

### Recommendation and evidence

Every recommendation must carry both an evidence class and an applicability
scope.

Evidence classes:

- `formal`: theorem or proposition, with a source and its preconditions;
- `model`: analytic or simulated model, with model version, parameters, and
  valid range;
- `empirical`: benchmark result, with dataset, sample count, and method;
- `heuristic`: a candidate worth testing, explicitly not a guarantee.

Applicability scopes:

- `general`: circuit-independent rule;
- `family`: applies to a detected circuit family or structure;
- `hardware`: applies only to a specified hardware profile or noise model.

For each recommendation, record the claim, evidence reference, scope, checked
conditions, conditions that remain unknown, and the resulting action. A formal
claim must not appear as applicable until its conditions are established. If a
condition cannot be evaluated, report `unknown` rather than treating it as
true.

## Data provenance

Every external estimate must preserve enough information to reproduce and
interpret it:

- tool name and version;
- original metric name and value/unit;
- normalized metric name and value/unit, if normalization is valid, plus the
  conversion method and its assumptions;
- relevant input parameters and assumptions;
- source artifact or its digest;
- timestamp, when supplied by the source.

Never silently convert metrics with different meanings. If an adapter cannot
establish comparability, retain the original values and mark the comparison as
unavailable.

## Decision behavior

1. Build candidate routes from the circuit profile, user constraints, and
   available tool results.
2. Check theory-backed conditions and hardware/model applicability before
   accepting recommendations.
3. Mark each route `feasible`, `infeasible`, or `unknown` against the supplied
   constraints.
4. Show alternatives and the reason for the preferred route. Do not claim
   quantum advantage from a resource estimate alone.
5. If no route is feasible, report the limiting constraint and the gap. Do not
   dispatch a job.

The JSON Schema checks local field shapes. The planner must also check these
cross-field invariants:

- every route ID and constraint ID is unique;
- every route constraint check refers to a declared constraint;
- a `selected` decision names a route whose status is `feasible`;
- `no_feasible_route` has no selected route and no route marked `feasible`;
- a route is `infeasible` if a required constraint fails, `unknown` if none fail
  but a required check or input is unknown, and `feasible` only when all
  required checks pass;
- a comparable decision refers to existing routes with compatible metric
  definitions, units, and assumptions;
- an interval measurement has `lower <= upper`;
- a break-even value is only emitted for comparable metrics with compatible
  definitions, units, and assumptions.

The JSON Schema enforces the local relationship between decision outcome and
`chosen_route_id`. Referential checks between arrays and numeric relationships
remain planner-level validation; JSON Schema alone cannot establish them.

## Evaluation criteria for the first prototype

- The report can be reproduced from the same circuit, profiles, source results,
  and constraints.
- Every estimate and recommendation has traceable provenance and explicit
  assumptions.
- Tests cover a feasible route, an infeasible route, missing data, and an
  unevaluable theory condition.
- Incomparable metrics do not produce a ranking or break-even claim.
- Creating a plan has no side effects on providers and requires no provider
  credentials.

## Open decisions

- Keep the first input circuit-first, or include a structured application goal
  in the first prototype?
- Which two external tools should be supported first?
- Which constraints are required, and which remain optional?
- Which benchmark circuits and profiles should form the initial evaluation
  set?
