//! The state occupation call: its numbers against the estimator run directly
//! on each arm, its seeds, and what it refuses.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, ListArray, RecordBatch,
    StringArray,
};
use epistat_bindings::seed::slice_seed;
use epistat_bindings::{Kind, call};
use epistat_core::{Bootstrap, CaseWeights, Seed};
use epistat_survival::engine::SurvData;
use epistat_survival::engine::multistate::{self, MultistateOptions};
use epistat_survival::multistate::Stays;

const STATES: &str = "states = [\"a\", \"b\", \"dead\"]\n";

fn params(extra: &str) -> String {
    format!("ages = [0.5, 2.0, 3.0, 9.0]\n{STATES}replicates = 20\nseed = 5\nlevel = 0.9\n{extra}")
}

/// Six people, three in each arm, moving between a and b, one dying and two
/// leaving follow-up.
fn stays() -> RecordBatch {
    let column = |values: ArrayRef| values;
    RecordBatch::try_from_iter(vec![
        (
            "id",
            column(Arc::new(Int32Array::from(vec![0, 0, 1, 2, 2, 3, 4, 4, 5]))),
        ),
        (
            "start",
            column(Arc::new(Float64Array::from(vec![
                0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.5, 0.0,
            ]))),
        ),
        (
            "stop",
            column(Arc::new(Float64Array::from(vec![
                1.0, 3.0, 4.0, 2.0, 3.5, 2.5, 1.5, 4.0, 3.0,
            ]))),
        ),
        (
            "from",
            column(Arc::new(StringArray::from(vec![
                "a", "b", "a", "b", "a", "a", "b", "a", "a",
            ]))),
        ),
        (
            "to",
            column(Arc::new(StringArray::from(vec![
                "b", "dead", "gone", "a", "gone", "b", "a", "gone", "dead",
            ]))),
        ),
        (
            "weight",
            column(Arc::new(Float64Array::from(vec![
                1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.25,
            ]))),
        ),
        (
            "exposed",
            column(Arc::new(BooleanArray::from(vec![
                true, true, true, true, true, false, false, false, false,
            ]))),
        ),
        (
            "family",
            column(Arc::new(Int32Array::from(vec![0, 0, 0, 1, 1, 2, 3, 3, 3]))),
        ),
    ])
    .unwrap()
}

fn floats(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
    let column = batch.column_by_name(name).unwrap();
    column
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .iter()
        .collect()
}

fn texts(batch: &RecordBatch, name: &str) -> Vec<String> {
    let column = batch.column_by_name(name).unwrap();
    column
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .map(|v| v.unwrap().to_owned())
        .collect()
}

/// The rows of the exposed arm as the estimator reads them: states a, b and
/// dead are codes 1, 2 and 3, and leaving follow-up is 0.
struct Exposed {
    start: Vec<f64>,
    stop: Vec<f64>,
    to: Vec<i32>,
    from: Vec<u32>,
    id: Vec<u32>,
    family: Vec<u32>,
    weight: Vec<f64>,
}

fn exposed() -> Exposed {
    Exposed {
        start: vec![0.0, 1.0, 0.0, 0.0, 2.0],
        stop: vec![1.0, 3.0, 4.0, 2.0, 3.5],
        to: vec![2, 3, 0, 1, 0],
        from: vec![1, 2, 1, 2, 1],
        id: vec![0, 0, 1, 2, 2],
        family: vec![0, 0, 0, 1, 1],
        weight: vec![1.0; 5],
    }
}

fn data(arm: &Exposed) -> SurvData<'_> {
    SurvData::builder(&arm.stop, &arm.to)
        .n_codes(3)
        .entry(&arm.start)
        .id(&arm.id)
        .istate(&arm.from)
        .cluster(&arm.family)
        .weights(CaseWeights::new(&arm.weight).unwrap())
        .build()
        .unwrap()
}

const TIMES: [f64; 5] = [1.0, 2.0, 3.0, 3.5, 4.0];

#[test]
fn each_arm_is_the_estimator_on_its_own_rows() {
    let result = call("state_occupation", &stays(), &params("")).unwrap();
    assert_eq!(result.num_rows(), 2 * 4 * 3);
    let arm = exposed();
    let direct = multistate::estimate(&data(&arm), &TIMES, &MultistateOptions::default()).unwrap();
    let estimate = floats(&result, "estimate");
    let at_risk = floats(&result, "at_risk");
    // Age 2.0 reads stop time 2.0, the second; age 3.0 the third.
    for (row, time) in [(3, 1), (6, 2)] {
        for state in 0..3 {
            assert_eq!(
                estimate[row + state],
                Some(direct.probabilities()[time * 3 + state])
            );
            assert_eq!(at_risk[row + state], Some(direct.at_risk()[time]));
        }
    }
    assert_eq!(texts(&result, "arm")[..12], ["exposed"; 12]);
    assert_eq!(texts(&result, "state")[..3], ["a", "b", "dead"]);
}

#[test]
fn before_the_first_stop_the_initial_distribution_and_past_the_last_nothing() {
    let result = call("state_occupation", &stays(), &params("")).unwrap();
    let estimate = floats(&result, "estimate");
    // Exposed: two of three people open in a, one in b.
    assert_eq!(estimate[..3], [Some(2.0 / 3.0), Some(1.0 / 3.0), Some(0.0)]);
    assert!(floats(&result, "lower")[..3].iter().all(Option::is_none));
    assert!(floats(&result, "at_risk")[..3].iter().all(Option::is_none));
    // Age 9 is past the exposed arm's last stop, 4.
    assert!(estimate[9..12].iter().all(Option::is_none));
}

#[test]
fn the_draws_are_the_bootstrap_of_the_arm_from_its_seed() {
    let result = call("state_occupation", &stays(), &params("draws = true\n")).unwrap();
    let draws = result
        .column_by_name("draws")
        .unwrap()
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap()
        .clone();
    let arm = exposed();
    let seed = epistat_rng::replicate_seed(Seed(5), 0);
    let direct = multistate::bootstrap(
        &data(&arm),
        &TIMES,
        &[],
        0.0,
        Bootstrap::new(20, seed),
        &MultistateOptions::default(),
    )
    .unwrap();
    // Row 4: age 2.0, state b, stop time 2.0 at position 1.
    let values = draws.value(4);
    let values = values.as_any().downcast_ref::<Float64Array>().unwrap();
    let expected: Vec<f64> = (0..20).map(|r| direct.values()[r * 15 + 3 + 1]).collect();
    assert_eq!(values.values().to_vec(), expected);
    assert!(draws.is_null(0), "no draws before the first stop");
    let replicates = result
        .column_by_name("replicates")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!((replicates.value(0), replicates.value(4)), (0, 20));
}

#[test]
fn a_slice_names_each_arms_seed() {
    let sliced = call(
        "state_occupation",
        &stays(),
        &params("draws = true\nslice = \"model\"\n"),
    )
    .unwrap();
    let arm = exposed();
    let direct = multistate::bootstrap(
        &data(&arm),
        &TIMES,
        &[],
        0.0,
        Bootstrap::new(20, Seed(slice_seed(5, "model:exposed", 0))),
        &MultistateOptions::default(),
    )
    .unwrap();
    let draws = sliced
        .column_by_name("draws")
        .unwrap()
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap()
        .value(4);
    let draws = draws.as_any().downcast_ref::<Float64Array>().unwrap();
    assert_eq!(draws.value(0), direct.values()[3 + 1]);
}

#[test]
fn the_time_in_state_takes_a_slice_of_its_own() {
    let drawn = |slices: &str| {
        let result = call(
            "state_occupation",
            &stays(),
            &params(&format!("time_in_state = true\norigin = 0.0\n{slices}")),
        )
        .unwrap();
        (floats(&result, "lower"), texts(&result, "measure"))
    };
    let (plain, measure) = drawn("slice = \"model\"\n");
    let (same, _) = drawn("slice = \"model\"\ntime_in_state_slice = \"model:expectancy\"\n");
    assert_eq!(plain, same, "the default written out");
    let (other, _) = drawn("slice = \"model\"\ntime_in_state_slice = \"years\"\n");
    let of = |values: &[Option<f64>], name: &str| -> Vec<Option<f64>> {
        values
            .iter()
            .zip(&measure)
            .filter(|(_, m)| *m == name)
            .map(|(v, _)| *v)
            .collect()
    };
    assert_eq!(of(&plain, "occupation"), of(&other, "occupation"));
    assert_ne!(of(&plain, "time_in_state"), of(&other, "time_in_state"));
    let error = call(
        "state_occupation",
        &stays(),
        &params("time_in_state_slice = \"years\"\n"),
    )
    .unwrap_err();
    assert!(error.message.contains("time_in_state_slice"), "{error:?}");
}

#[test]
fn the_time_in_state_integrates_the_curve_from_the_origin() {
    let result = call(
        "state_occupation",
        &stays(),
        &params("time_in_state = true\norigin = 0.0\n"),
    )
    .unwrap();
    assert_eq!(result.num_rows(), 2 * 2 * 4 * 3);
    let measure = texts(&result, "measure");
    let estimate = floats(&result, "estimate");
    // Exposed, time in state to age 2.0: rows 12 to 23 hold the exposed
    // time in state, age 2.0 is the second age.
    assert_eq!(measure[12], "time_in_state");
    let total: f64 = estimate[15..18].iter().map(|v| v.unwrap()).sum();
    assert!((total - 2.0).abs() < 1e-12, "the states share the time");
    assert!(
        estimate[21..24].iter().all(Option::is_some),
        "past the last stop the time holds the last probabilities"
    );
}

#[test]
fn what_the_call_refuses() {
    let refused = |batch: &RecordBatch, extra: &str| {
        let error = call("state_occupation", batch, &params(extra)).unwrap_err();
        assert_eq!(error.kind, Kind::Input, "{}", error.message);
        error.message
    };
    let batch = stays();
    assert!(refused(&batch, "time_in_state = true\n").contains("origin"));
    assert!(refused(&batch, "time_in_state = true\norigin = 1.0\n").contains("before the origin"));
    let unknown = call(
        "state_occupation",
        &batch,
        &params("").replace(STATES, "states = [\"b\", \"dead\"]\n"),
    )
    .unwrap_err();
    assert!(
        unknown.message.contains("column from"),
        "{}",
        unknown.message
    );
    let twice = call(
        "state_occupation",
        &batch,
        &params("").replace(STATES, "states = [\"a\", \"a\"]\n"),
    )
    .unwrap_err();
    assert!(twice.message.contains("named twice"));
    // Person 0's second stay starts before the first ends.
    let mut columns: Vec<(String, ArrayRef)> = batch
        .schema()
        .fields()
        .iter()
        .map(|f| {
            (
                f.name().clone(),
                batch.column_by_name(f.name()).unwrap().clone(),
            )
        })
        .collect();
    columns[1].1 = Arc::new(Float64Array::from(vec![
        0.0, 0.5, 0.0, 0.0, 2.0, 0.0, 0.0, 1.5, 0.0,
    ]));
    let overlapping = RecordBatch::try_from_iter(columns).unwrap();
    let error = call("state_occupation", &overlapping, &params("")).unwrap_err();
    assert_eq!(error.kind, Kind::Input, "{}", error.message);
}

/// Stays where person 1 leaves in a at 1 and comes back in b at 2, and
/// person 4 leaves in b at 1.5 and comes back in a at 2.5.
fn stays_with_gaps() -> RecordBatch {
    RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int32Array::from(vec![0, 0, 1, 1, 2, 3, 4, 4])) as ArrayRef,
        ),
        (
            "start",
            Arc::new(Float64Array::from(vec![
                0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.5,
            ])),
        ),
        (
            "stop",
            Arc::new(Float64Array::from(vec![
                1.0, 3.0, 1.0, 4.0, 3.5, 2.5, 1.5, 4.0,
            ])),
        ),
        (
            "from",
            Arc::new(StringArray::from(vec![
                "a", "b", "a", "b", "a", "a", "b", "a",
            ])),
        ),
        (
            "to",
            Arc::new(StringArray::from(vec![
                "b", "dead", "gone", "a", "gone", "b", "gone", "gone",
            ])),
        ),
        (
            "weight",
            Arc::new(Float64Array::from(vec![
                1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5,
            ])),
        ),
        (
            "exposed",
            Arc::new(BooleanArray::from(vec![
                true, true, true, true, true, false, false, false,
            ])),
        ),
        (
            "family",
            Arc::new(Int32Array::from(vec![0, 0, 1, 1, 1, 2, 3, 3])),
        ),
    ])
    .unwrap()
}

#[test]
fn a_return_in_another_state_is_refused_unless_it_is_a_delayed_entry() {
    let batch = stays_with_gaps();
    let error = call("state_occupation", &batch, &params("")).unwrap_err();
    assert_eq!(error.kind, Kind::Input, "{}", error.message);
    let refused = call("state_occupation", &batch, &params("gaps = \"refuse\"\n")).unwrap_err();
    assert_eq!(refused.message, error.message);

    let result = call(
        "state_occupation",
        &batch,
        &params("gaps = \"delayed_entry\"\ndraws = true\n"),
    )
    .unwrap();
    // The exposed arm as the stays the estimator reads: person 1's return
    // is bridged by a row of weight 0 in the gap.
    let (id, start, stop) = (
        [0, 0, 1, 1, 2],
        [0.0, 1.0, 0.0, 2.0, 0.0],
        [1.0, 3.0, 1.0, 4.0, 3.5],
    );
    let (from, to) = ([0, 1, 0, 1, 0], [1, 2, 3, 0, 3]);
    let family = [0, 0, 1, 1, 1];
    let data = Stays {
        person: &id,
        start: &start,
        stop: &stop,
        from: &from,
        to: &to,
        weight: Some(&[1.0; 5]),
        cluster: Some(&family),
    }
    .data(3)
    .unwrap();
    assert_eq!(data.as_data().n_rows(), 6, "one row in the gap");
    let times = [1.0, 3.0, 3.5, 4.0];
    let direct =
        multistate::estimate(&data.as_data(), &times, &MultistateOptions::default()).unwrap();
    let estimate = floats(&result, "estimate");
    let at_risk = floats(&result, "at_risk");
    // Age 2.0 reads stop time 1.0, age 3.0 reads 3.0.
    for (row, time) in [(3, 0), (6, 1)] {
        for state in 0..3 {
            assert_eq!(
                estimate[row + state],
                Some(direct.probabilities()[time * 3 + state])
            );
            assert_eq!(at_risk[row + state], Some(direct.at_risk()[time]));
        }
    }
    // Between 1 and 2 nobody of person 1 is at risk; from 2 they are in b.
    assert_eq!(direct.at_risk()[0], 3.0);
    let replicated = multistate::bootstrap(
        &data.as_data(),
        &times,
        &[],
        0.0,
        Bootstrap::new(20, epistat_rng::replicate_seed(Seed(5), 0)),
        &MultistateOptions::default(),
    )
    .unwrap();
    let column = result
        .column_by_name("draws")
        .unwrap()
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap()
        .value(7);
    let column = column.as_any().downcast_ref::<Float64Array>().unwrap();
    let expected: Vec<f64> = (0..20)
        .map(|r| replicated.values()[r * 12 + 3 + 1])
        .collect();
    assert_eq!(column.values().to_vec(), expected);
}

#[test]
fn without_a_gap_the_delayed_entry_changes_nothing() {
    let extra = "draws = true\ntime_in_state = true\norigin = 0.0\n";
    let plain = call("state_occupation", &stays(), &params(extra)).unwrap();
    let entry = call(
        "state_occupation",
        &stays(),
        &params(&format!("{extra}gaps = \"delayed_entry\"\n")),
    )
    .unwrap();
    assert_eq!(plain, entry);
}

#[test]
fn a_stay_of_no_length_is_refused_under_either_rule() {
    let batch = stays();
    let mut columns: Vec<(String, ArrayRef)> = batch
        .schema()
        .fields()
        .iter()
        .map(|f| {
            (
                f.name().clone(),
                batch.column_by_name(f.name()).unwrap().clone(),
            )
        })
        .collect();
    // Person 1's only stay starts and stops at 4.
    columns[1].1 = Arc::new(Float64Array::from(vec![
        0.0, 1.0, 4.0, 0.0, 2.0, 0.0, 0.0, 1.5, 0.0,
    ]));
    let instant = RecordBatch::try_from_iter(columns).unwrap();
    for gaps in ["refuse", "delayed_entry"] {
        let error = call(
            "state_occupation",
            &instant,
            &params(&format!("gaps = \"{gaps}\"\n")),
        )
        .unwrap_err();
        assert_eq!(error.kind, Kind::Input, "{gaps}: {}", error.message);
    }
}
