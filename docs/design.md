# Design

epistat-bindings puts the epistat crates behind one Python package and one R
package that make the same calls through the same Rust code. A study declares
its design in a specification file, and the packages read it and pass it on.

## Layout

| path | what |
| --- | --- |
| `crates/epistat-bindings` | the core: the specification reader, the reading of typed columns from Arrow, the crossing through the C data interface, and the coarse calls |
| `python` | the PyO3 crate and the Python package `epistat`, built with maturin, with no runtime dependency |
| `r/epistat` | the R package `epistat`, with its extendr crate in `src/rust` |
| `compare` | the check that Python and R give the same bits on the same frames |

The core holds everything that decides a number or a message. The PyO3 and
extendr crates only move pointers and strings, and raise the core's errors in
their language. Each exports the same two functions: one that reads a
specification and one that runs a call.

Considered and rejected: separate bindings per language over the method
crates, which is what the R prototype was and what would put the adaptation
code in two places; and frames inside epistat-register, which keeps its rule
of plain slices.

## Coarse calls

A call is named by the estimand `kind` of the specification, takes whole
frames by name and a table of parameters, and returns one frame.
`estimate(kind, frames, params)` is the one entry point. Each package
exports a fixed set of functions, `read_spec`, `plan`, `estimate`, `kinds`
and `describe`, and names no estimator.

An estimator is a type implementing the `Estimator` trait of the core: its
kind, its parameters as a serde type, which is also its section of a
specification, the named frames it reads with their columns, and the columns
of its result. The registry in the core's `lib.rs` lists each estimator on
one line and generates the dispatch, the list of kinds and `describe`, which
reads the parameters' documentation from their JSON schema. A new estimator
is therefore its module and one line in the registry, which
`tools/check-new-kind.sh` checks in CI. A debug build checks each result
against the columns its estimator declares, so the tests keep the
declarations true.

A specification section of a kind with no section type of its own is read
generically: the keys every section has (`outcomes`, `of`, `by`,
`replicates`) and the kind's parameters, which the plan checks against the
kind's own type. The plan makes one call per outcome, or one per call of the
estimand named by `of`, whose result is the frame, and adds the replicates,
seed and level of `[inference]`, `by` and a slice where the kind takes them.
The estimators that predate the trait keep their section types and plan
functions.

A result follows one convention, `long`: identity columns, then
`estimate`, `lower` and `upper`, the counts, and `draws`, a list of the
replicates by position, with null rather than NaN for an undefined value.
`combine` follows it and forms intervals, differences, ratios, shares and
weighted sums of earlier results' draws with epistat's `Replicated`. The
estimators that predate the convention keep their own columns, which
`describe` lists, until each moves.

The parameters cross as TOML text. Python and R each write it from their own
values, and the core reads it once, with the same checks and messages for
both. Numbers are written so that they read back as the same double: Python's
shortest round-trip form and R's 17 significant digits.

Considered and rejected: one exported function per estimator, whose count
grows with the methods, and typed functions per estimator in each package,
which put every estimator's parameters in three places; the trait in
epistat itself, which would change epistat's public interface while the
registry settles; and parameters converted from R lists and Python
dicts by serde adapters in each crate, which would be two conversions that
can differ, for example on whether an R vector of length one is a value or an
array.

`state_occupation` fits each arm on its own rows, as two analyses with their
own people, clusters and seeds, and reads the curve at the last stop time at
or before each age. Its frame holds one row per stay with text states, so a
model's state space is a parameter and not a coding the caller must agree
with. Stays of no length and stays that overlap are refused rather than
repaired: joining or dropping such stays is a choice about the data, which
belongs where the frame is built. A return after a gap in another state is
refused by default too. With `gaps = "delayed_entry"` it is a new entry into
the risk set of the state returned in, at the return, the rule of epistat's
`multistate::Stays::data`, which bridges the gap with a row of weight 0. A
register that misses a year's status has such gaps, and reading the return
as an entry assumes, as for censoring, that the missing year says nothing
about the process. The rule belongs to how an outcome's stays are recorded,
so a state outcome declares it and the plan passes it to the call.

`risk_difference` returns with each difference what a reader needs to judge
it: the two arms' incidences, their rows, their events by the age and the
number of replicates. `risk_ratio` is its ratio scale, with the same cells,
draws and seeds. It returns each arm's incidence and their ratio, and forms
the ratio of a replicate from the two arms of that replicate, so the
interval is that of the ratio. A ratio is undefined where the comparator's
incidence is not positive, in the estimate and in a replicate.

`concordance` and `outcome_gap` compare classifications with a reference,
such as case status from a look-back cut short against status from the
complete history. Their bootstrap resamples whole clusters with
replacement, as the agreement measures need, where the survival calls
reweight them. `concordance` bootstraps each slice, all rows and each group,
over its own clusters; `outcome_gap` bootstraps each classification over
every cluster of the frame. The classifications are columns the caller
builds, so the plan leaves them for the caller to add. With a least
sensitivity or kappa, `concordance` also says whether each classification
is adequate.

`mean_difference` compares weighted means and quantiles of amounts or
indicators between the arms, in the whole frame and in each level of a
subgroup axis, at each age or over all of a cell's rows, and sums the mean
differences over the ages into a total per person. Its bootstrap reweights
clusters with fractional random weights, the same in every cell and
statistic of the call, so the ages, the cells and the statistics are
dependent as their estimates are. The parts of a mean difference, such as
the share with any income and the mean among those with some, are value
columns the caller builds; one call then draws them together. The school
absence contrasts are mean differences of one row per person, without ages.
With `margins` naming an amount, the call also returns the two parts of its
mean difference, the gap in the share with any of it times the comparators'
mean among those with some, and the exposed share with some times the gap in
that mean. They are formed from the result's own rows of those two means, so
the caller builds the two columns and no more. A part has no draws of its
own: its interval is that of the mean difference it scales, times the
factor, which leaves out the uncertainty of the factor.

Considered and rejected for the parts: deriving the two columns inside the
call from the amount, which would need the call to drop the rows where the
amount is not observed, and so draw fewer clusters than a frame of observed
rows; and a draw of each part from the replicates of both means, which would
give another interval than the one the parts have been reported with.

`mean_contrasts` gives the weighted mean or share of each arm in windows of
rows, such as ages or bands of ages that may overlap, with sums over pools of
windows and contrasts of two windows. `mean_difference` reads one column of
ages and its cells do not overlap; here the caller names the windows, and
every statistic of the call reads the same replicate weights, so shares of
the levels of one category sum to one in every replicate. Its sums are
correctly rounded, so the order of the rows does not matter.

`resampled_mean_difference` is the difference of two groups' weighted means
with whole clusters resampled, not reweighted. It is a kind of its own and not
a parameter of `mean_difference`, since the two bootstraps share neither the
draws nor the sums, and the cells, ages and quantiles of that call have no
resampled form in the core.

`heterogeneity` compares the effect at two levels of one axis: the
difference of their risk differences and the ratio of their risk ratios.
The two levels' arms are those of `risk_ratio` under the shared draw, and a
replicate's contrasts are formed from that replicate's four incidences, so
the levels and the two scales share their draws and the intervals are those
of the contrasts. The algebra is `Replicated`'s from epistat-inference.

`e_value` reads the result of `risk_ratio` and adds the E-values of
VanderWeele and Ding, of the ratio and of the limit of its interval nearer
one, from epistat-epi. It draws nothing. A percentile interval need not hold
its own estimate, which epistat-epi refuses for an estimate with its
interval, so the limits are passed one at a time. With the arms' incidences
it also gives the ratio of not having the outcome, whose E-value differs
from the ratio's for a common outcome.

`markov_test` is the Titman-Putter test of the Markov property for chosen
transitions, in each arm, on the frame of `state_occupation`. Unlike that
call it repairs two patterns of register stays rather than refusing them,
because the repair is part of epistat's test data: a stay of no length is
joined to the stay it ends, and a return in another state after a gap
becomes a row of weight 0 that the unweighted test leaves out. The
qualifying states come from the frame, the origin and every state that
leads into it, so a caller does not list them per transition. A seed is
named per transition and arm, which keeps the p-value of one transition
fixed when another is added.

`kitagawa` splits the gap between the arms in a weighted mean by the
levels of an intermediate variable, at both arms' means as reference, and
bootstraps the parts by drawing families. The point totals are fixed-point
sums, as in the other weighted calls. Each family's totals are Kahan sums in
row order, which is how polars sums a column within the groups of a
`group_by`, so a caller that forms the cluster totals in polars gets the
same draws. Only the families of rows that enter a total are drawn: a family
whose outcomes are all missing adds nothing to a replicate except a smaller
share for the others, which would widen the interval without information.

`equity` gives the effect at each level of an axis at its own mix of
groups and at a reference level's, with the gap to the reference split into
a case-mix part and a part within groups, from epistat's
`aalen_johansen::case_mix` under one shared draw. The comparators are
weighted to each level's exposed within the strata of the comparison keys,
so the frame's weight is not read. The share in a status at one age is the
same call on a frame whose time is that age, which the plan describes in
the call's note. A reference that is not a level of the frame gives no rows
rather than an error, because a reporting set may lack a level that the
whole cohort has.

`within_family` fits the linear model with an intercept per family, or one
common intercept on the same people, by epistat's `glm::within`. It chooses
its rows itself: a row with a missing value or term is left out and
counted, and only families with two or more people left enter, under
either centre, so the pooled fit is on the people of the within-family fit.
The caller orders the rows, which the replicates' Kahan sums follow. A term
left out as aliased has a null estimate and no interval.

`negative_control` compares the arms' means per level of an axis and
standardises the level differences to a reference mix, with pools of levels
and contrasts of pools, by epistat's `bootstrap::standardised`. It weights
the rows itself rather than reading a `weight` column, because the weights
depend on which people have an observed value: a comparator weighs
`n_E(s) / n_C(s)` and an exposed person `n_E(s) / n_E,L(s)` over the rows
with a value in strata holding both arms. The pool over every level is
always present and named `standardised`. Its parameters are the first that
are tables: `shares` maps a level to its share, and `pools` and `contrasts`
are arrays of tables so their rows keep the order given. The Python and R
writers of parameters turn a mapping or a named list into an inline table.

`sequence_typology` fits a typology of people's sequences of states and
gives each arm's share of each type with a family bootstrap of the
difference, and the stability of the typology under random family weights,
by epistat's `typology_report`. A sequence is a text of one character per
position, and the states are the characters that occur, in code point
order, so a caller need not pass an alphabet. The fit's restarts draw from
the root seed itself rather than from a slice, as the fit has no
replicates, and each stability replicate takes its own slice seed. The
same call checks the typology against four null models (Studer's
parametric bootstrap), reports the fit at other numbers of types, refits it
under a second distance and compares it with a `reference` partition of
the same people, such as the types of a fit over a longer window, which
its `assignment` rows give. Like the share bootstrap with its `slice`, the
null models draw from the root seed unless given `null_slice`. The result stacks these parts in one frame, marked by `part`, because they
all come from one fit and a second call would refit it.

`descriptives` and `flow` hold no estimator. `descriptives` gives the counts,
shares, means and standard deviations of a baseline table by the levels of
named columns, and `flow` the people left after each of a sequence of
criteria. They are here so that a study's descriptive tables come from the
same specification, frames and runs as its estimates. A share is read over
the people in whom the column is observed, or with `among` over those with
another flag, since most shares of a descriptive table have a denominator of
their own. With `weight` the counts stay numbers of people, since a reader and
a disclosure rule need those, and the shares are of the weights, whose sums the
result also gives. A weighted mean of one arm is a row of `mean_contrasts`,
which also gives its interval. `flow` reads a criterion only
for the people who reach it, because what decides a later criterion is often
not looked up for the people an earlier one excluded, and a row may stand for
several people, so that a frame can hold a group known only by its size.

`balance` compares the covariates of two arms by their standardised mean
difference. It reads the samples before and after matching stacked in one frame,
because the variances of one of them, the `reference`, scale the differences of
all: with a scale of its own a matched sample that varies less would look worse
balanced, and one that varies more better.

`hazard_ratio` fits up to three models on one frame: the cause-specific hazard,
the subdistribution hazard, and the cause-specific hazard with a baseline for
each family. They answer different questions and are read side by side, so they
share a call. It has no covariates, since a comparison group is weighted or
matched before it, and no bootstrap, since the family-robust standard error
serves a log hazard ratio.

`missed_exposure` reads risk differences and corrects them for exposed people
the records missed, who are counted among the comparators. The sensitivity is
estimated elsewhere, so each row brings its own sample of it, such as the
replicates of a `concordance`, and the limits carry its error beside that of the
difference. The caller pairs each difference with a sensitivity and a prevalence
of the same people, and decides whether the correction may be shown, since both
are choices of the study. A sensitivity that implies more exposed people than
there are gives no correction: the point is null, and such draws are counted in
`discarded`. Considered and rejected: a seed per row or per call. The rows of
such a table are read against each other, and with shared draws they do not
differ by chance.

`incidence_curves` gives the curves a `risk_difference` reads at its ages, with
the weight and the people at risk at every exit time. A figure draws them, and a
disclosure rule reads from the people at risk how far each may be drawn. It has
no bootstrap, since an interval belongs to an age and `risk_difference` and
`risk_ratio` give it there. With an `entry` column the risk set holds only those
already under observation, for a clock other than the one follow-up starts on.

`totals` sums columns of terms over people, with one total as a share of
another, for statements about numbers of people: the excess of an outcome
among the exposed, the part of it one group carries, the exposed share of
everyone with the outcome. The caller forms the terms, since what makes the
parts add to the whole is how the weights of the comparators are divided
between the groups, which is a choice of the study. The bootstrap is of pairs,
whole families drawn with replacement, from epistat's `cluster_totals`.

`rescale` holds no estimator. It multiplies the estimates of an earlier call
and their limits by a number of people, or divides them by a number of units
such as birth cohorts, or both, so that a table of numbers of people cannot drift from
the differences it restates.

## Clusters

Every bootstrap draws one weight per cluster, from the `family` column. A
column of integers holds codes and is used as given, so a caller that has
coded its clusters keeps its draws. Any other column holds labels, text or a
factor, and the labels are numbered from 0 in the order they first appear in
the frame's rows; a factor is read by its labels, not its level order. A
call that takes an arm or a cell out of the frame keeps those codes, and the
estimator numbers the clusters present in its rows by their codes. The order
of first appearance needs nothing beyond the frame, does not depend on how
labels sort as text in one language or another, and is the order a frame
library keeps when it numbers groups by `unique(maintain_order=True)`.

Considered and rejected: numbering labels in their sorted order, which
depends on the type and collation of the labels; and renumbering integer
codes by first appearance as well, which would move the draws of every
caller that has coded its clusters already.

## How a frame crosses

Arrow is the interface on both sides, and neither package depends on a frame
library. A frame enters through the Arrow C data interface: in Python, any
object of the Arrow PyCapsule interface, with `__arrow_c_stream__` or, for a
single batch, `__arrow_c_array__`, which Polars, pyarrow, pandas and DuckDB
objects all have; in R, a data frame or any object `nanoarrow` turns into a
stream. The core takes over the buffers without copying. A column of the type
the estimator reads is borrowed. A column of another type is converted only
when every value converts exactly, such as whole numbers held as doubles in R
or 64-bit integers in Polars. A stream of several batches is joined into one,
which copies.

The result leaves the same way. Python receives an `ArrowFrame`, an object of
the same PyCapsule interface that the caller hands to the library it uses,
`polars.DataFrame(result)` or `pyarrow.table(result)`; each import shares the
result's buffers. R receives a data frame, converted by `nanoarrow` from the
result stream. The Python package has no runtime dependency; the R package
imports `nanoarrow` and `jsonlite`, both small and without system libraries.

The import and export are the only unsafe code, in one module of the core.

Considered and rejected:

- Polars as the Python interface, taking and returning Polars frames. It ties
  every caller to one library and its release cycle, and R has no Polars.
- pyarrow as a hard dependency. It is a large wheel, and the PyCapsule
  interface gives the same zero-copy exchange without it.
- `pyo3-arrow` and `arrow-extendr`, which provide the capsule handling but pin
  their own Arrow and binding versions, for about 100 lines written here.
- The R `arrow` package instead of `nanoarrow`. It needs the Arrow C++
  library, which `nanoarrow` does not.

## Errors and missing values

An error has a kind and a message. The kinds are a specification that is not
valid, input that a call refuses, and something not done yet. Python raises
`SpecError`, `InputError` or `UnsupportedError`. R raises a condition of class
`epistat_spec_error`, `epistat_input_error` or `epistat_unsupported_error`,
each also `epistat_error`. A specification error starts with the dotted path
of its key, and an input error names the column and, for a value, the row.

Missing input is refused, not dropped or filled. A null in a column read by a
call is an error naming the column and its first null row. Two kinds of
column are the exception, because a null there is part of what the
estimand means rather than a gap in the data: a grouping column of
`concordance`, where a null puts the row in no group, and an outcome or
value column that a call averages, where a null marks a value that is not
observed. Such a row enters no mean, and its cluster is still drawn, so the
draws do not depend on which values are observed. A value that is
undefined in the result, such as a risk difference past the last time both
arms are observed, is null in Arrow, which is `None` in the Python libraries and `NA` in R.
NaN is never used to mean undefined.

## The specification

The schema ships with this repository, and each study's instance lives with
the study. The reader parses TOML into typed values, refuses unknown keys and
values outside a closed vocabulary, checks the references between tables,
and checks each arm by applying its changes and reading the result as a
specification of its own. Outcome builders and estimand kinds each take their
own options and refuse others.

`[spec] version` is `"MAJOR"` or `"MAJOR.MINOR"`. A minor version adds keys
and a major version may remove or change them. A reader reads one major
version up to the minor version it knows, and refuses a later minor version
rather than ignoring keys it does not know, and refuses a key in a file that
declares a minor version older than the key. Version 0.1 added two keys.
`headline = true` on an estimand declares it a headline estimand, which an
arm's `estimands = "headline"` runs. `[builders.<group>.<name>]` sets a
builder's options for the whole study, and an outcome's own option overrides
it for that outcome, so a rule the study applies everywhere is written once
and an arm can change it with one key. The schema is the Rust types;
a JSON Schema for editors can be generated from them when someone needs one.

Version 0.2 added:

- `[time] curve_grid`, the points at which the cumulative incidence curves
  and their ratio bands are read besides the reported ages;
- diagnosis markers, `kind = "diagnosis"` with ordered `categories` of
  ICD-10 code starts, `otherwise` and `diagnosis_positions`;
- the kinds `heterogeneity`, a refinement of an estimand with a `low` and a
  `high` level on one axis, and `equity`, with `of`, `by`, a `reference`
  level per axis and the `mix` the levels are standardised over;
- `statistics`, `profile_ages` and `cumulative` on a `mean_difference`;
- `states` and `ages` on a `rank_sets`, which ranks a state outcome by the
  share of people in a group of its states;
- `by` and `replicates` on a `school_absence`.

From 0.2 a `rank_sets` must name the column it ranks; an older file may
leave it out, and the plan lists such a call as one that does not run.

Version 0.3 added the keys that let four kinds run, each with the
smallest set that covers a study's use of the kind:

- `transitions`, a table from a state outcome to its `[from, to]` pairs,
  and `landmarks` on a `markov_test`;
- `outcomes`, `states`, `measures`, `age`, `mediator` and `mediator_age`
  on a `kitagawa`, which then names its own values instead of refining an
  estimand with `of`;
- `outcomes`, `states`, `measures`, `ages` and `specifications` on a
  `within_family`, each specification a `name`, the `terms` fitted
  besides the exposure and a `pooled` flag;
- `by`, `values`, `pools` and `contrasts` on a `negative_control`, the pools
  and contrasts as tables by name;
- `replicates` on the last three.

A value of a `kitagawa` or a `within_family` is an event outcome by an age,
a named group of a state outcome's states at an age, or a measure of an
amount outcome at an age, and its column is named after it. These estimands
without their 0.3 keys are planned as calls that do not run, so a 0.2 file
still plans.

Version 0.4 added `gaps` on a state outcome, how its stays read a return
after a gap in another state: `"refuse"`, as without the key, or
`"delayed_entry"`. It is a key of the outcome rather than of an estimand
because it says what the recorded stays mean, the same for every call that
reads them.

Version 0.5 added the keys that let a plan ask for what a study reports
where 0.4 left the caller to derive it:

- `interactions` on a `risk_difference` that refines another, a list of
  `{ by, low, high }`. Each is planned as a `heterogeneity` call on the
  difference scale under the slice `interaction:<label>:<axis>`, so the
  plan names the two levels compared rather than asking for every axis's
  draws as `interaction = true` does;
- `indicators` on a `within_family`, a table from a name to
  `{ measure, at_most }`: a value of 1 where a measure of an amount outcome
  is at most the threshold, such as having no wage income;
- `sample` and `values` on a specification of a `within_family`: the
  Boolean column whose true rows the model is fitted on, and a table from a
  value to the ages it is fitted at, so a check refitted on a smaller
  sample is a specification of its own, with its own seeds;
- `draws`, `adequacy` and `definition` on a `concordance`: the first
  comparison's draws, the least sensitivity and kappa of an adequate
  classification, which the call reports as `adequate`, and a second
  comparison of other case definitions with the same reference, in the rows
  where its `restrict` column is true, seeded from the slice
  `definition_comparison`;
- the builder `income.faik`, family income, an amount builder that takes
  the options of `income.ind`.

Version 0.6 added `ages` on an estimand of a kind that has no section of its
own in the specification. A kind that takes `ages` is given them; for another
kind each age is a call of its own with that reporting age, and each axis of
`by` likewise. The frame of one age can then be built from the cohorts
observed in full to it, without the kind knowing about cohorts.

Version 0.7 added what a `risk_difference` needs to state a study's
sensitivity analyses:

- `samples`, the names of groups of people, such as those with complete
  covariates. The caller selects and weighs each group, since the rule can
  change the weights or even the events, and stacks the groups in one frame
  with the column `sample`. Each is a cell with a draw of its own, so a
  person in two samples is in two independent analyses, as when each is run
  on its own frame;
- `ages`, the ages every reporting set is read at, where a table shows each
  outcome at the same ages;
- `slice`, the name of the seeds, with `{label}`, `{outcome}` and `{axis}`,
  so that two estimands over the same outcomes do not share a stream.

An `equity` without `states` takes `outcomes`, the event outcomes it keeps of
the estimand it refines, and `ages` in the same way. A `mean_difference`
takes `ages` and `slice`, with `{label}` the measure, so that a profile can be
read again at chosen ages in other people.

A `heterogeneity` takes `slice`, and `own_weights` for two levels that are
samples, such as the people of two exposure definitions. Each sample has
comparators weighted to its own exposed people, so the levels keep the weights
of the frame and are not standardised, and the one draw pairs the people the
samples share.

In the `slice` of a `risk_difference` or `risk_ratio` the level of a cell ends
the name, or takes the place of `{level}` where the slice has it, so a table
whose seeds name the level first keeps them. In the `slice` of a kind without
a section of its own `{outcome}` and `{age}` are those of each call.

The builder `population.exits` gives death and emigration as event outcomes.
The exit an outcome reads is its event, and the other exit is treated as
`[time]` says.

Version 0.8 added what a study needs to read one outcome twice:

- `ages`, `slice` and `time_in_state_slice` on a `state_occupation`. A
  sensitivity analysis on another grid is a second estimand over the same
  outcome, and without names of its own it would draw the first one's seeds;
- `mediator_columns` and `ages` on a `kitagawa`. The levels split over need
  not be a state at an age: a band of school marks is a column of the people.
  Each column and age is a call of its own;
- the kind `balance`, and `weight` on a `descriptives`, for the tables that set
  a comparison group beside the people it is weighted to;
- the kind `incidence_curves`, for the curves behind a difference at an age;
- the kinds `totals` and `rescale`, for numbers of people, and `scales` on an
  estimand that reads another, since a number of people restates a difference
  and not a ratio;
- `unit` on a `mean_contrasts`, the number of people behind rows that are years
  of life. A share over person-years may rest on few people, and its reader and
  a disclosure rule ask how many.

Version 0.9 added the kind `hazard_ratio`.

Version 0.10 added the kind `missed_exposure`. The parts of a version are
numbers, so 0.10 follows 0.9.

Considered and rejected for version 0.7: a filter language for the samples, which would have
to express reweighting, and one estimand per sample, which repeats a section
for each restriction.

## The plan

`plan(spec, arm)` turns a specification, or one of its arms, into the calls
its estimands make: for each, the kind, the parameters, and what its frame
holds. The ages are the outcome's `reported_at`, and for the cumulative
incidence of an estimand over outcomes also the curve grid; the replicates,
root seed and level come from `[inference]`, or the estimand's own
replicates; `by` is the estimand's. A call that reads another call's result,
as `e_value` reads the ratio bands, names that call's slice in `reads`. Loading data stays outside the packages. A call names
the outcome it reads, the reporting age to which its cohorts are observed
in full, the subgroup axis of a call per axis, and the columns its frame
must have, and the caller builds the frame. Where the caller supplies
something the specification cannot, such as the reference shares of a
negative control, the note says so. An estimand the plan cannot run as
declared is listed with `runs = false` and a note. A typology's null
models and second distance run in its call, and its shorter window is a
second call whose `reference` column the caller fills from the first
call's assignments.

Every bootstrap draws from the one root seed through a slice, a short text
naming the analysis, such as `primary:<outcome>` or
`subgroup:<axis>:<outcome>`. The seed of a slice is the first 48 bits of
SHA-256 of `"<root>|<slice>|0"`. A hash rather than a counter means that
adding or reordering analyses leaves the seeds of the others unchanged. The
risk difference takes the slice as a parameter, so a per-cell draw seeds
each cell by its own slice, `<slice>:<level>`, at the cost of the core
knowing the rule.

Considered and rejected: seeds written into the specification, one per
analysis, which would make the file long and every new subgroup level a
new key; and seeds numbered in the order of the calls, which would move
every seed after an analysis that is added.

## Running a specification

A study's tables come from three steps, and only the middle one is in the
packages.

1. The caller builds frames. A frame is one outcome, at one reporting age,
   for one subgroup axis where the call has one: the call's `outcome`,
   `reporting_age` and `axis` say which, and `columns` names what it must
   hold. Building it means reading the registers, applying the outcome's
   builder, keeping the cohorts observed in full to the reporting age,
   coding the event, the arm and the design weight, giving each row its
   cluster as a code from 0 or a label, and, under a standardised design,
   the per-axis reweighting the plan's note describes. Columns a call
   compares, such as the classifications of a concordance or the two
   columns a mean difference is split by, are the caller's too, and the
   note names them.
2. The packages run the plan. `plan(spec, arm)` lists the calls, and
   `estimate(call.kind, frame, call.params)` runs one. The parameters go
   in unchanged: the seeds of every call are fixed by the specification's
   root seed and the call's slice, so a caller that edits them leaves the
   study's draws.
3. The caller writes tables. Each result is tagged with the identity of
   its call, `estimand`, `outcome`, `label`, `reporting_age` and `axis`,
   as leading columns, and the results of one estimand are stacked into one
   table named by the estimand's key in the specification. The disclosure
   rules of the data owner are applied to that table before it leaves the
   server.

The loop of step 2 is short enough that each package could offer it as a
`run(spec, frames)` that takes a function from a call to its frame and
returns the tables. It is not offered yet: the frames of a large study do
not fit in memory together, the order in which a caller builds them is
where its run time goes, and a caller that holds the loop can cache a frame
across the calls that share it.

What stays outside on purpose: reading registers, building outcomes,
disclosure control, and the layout of files. These differ between data
owners and servers, and the packages' results do not depend on them once
the frame is fixed.

## Python and R identical

Both packages hand the same Arrow columns and the same parameter text to the
same function of the core, so they run the same arithmetic. `compare/` checks
this on generated register-shaped frames of up to 100,000 rows: every column
of every result, the bootstrap draws included, must be equal bit for bit, with
inputs and results passed as Arrow IPC streams so that no number goes through
text. The packages' own tests cover each language's conversions, such as R
factors keeping their level order and doubles holding whole numbers.

Both builds use the stable toolchain the epistat crates require, and Rust
does not fuse multiplications and additions on its own, so the optimisation
settings of the two builds do not move a number.
