//! The weights_recomputed call: its numbers against the estimators run
//! directly, its seed, and what it refuses.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, ListArray, RecordBatch,
    StringArray,
};
use epistat_bindings::seed::slice_seed;
use epistat_bindings::{Kind, call};
use epistat_core::{Bootstrap, CaseWeights, Seed};
use epistat_survival::engine::SurvData;
use epistat_survival::engine::aalen_johansen::{StratumWeightOptions, stratum_weight_bootstrap};

const PARAMS: &str = "ages = [2.0, 4.0, 10.0]\ncause = 1\nreplicates = 40\nseed = 3\n\
                      level = 0.95\nstratum = [\"sex\"]\n";

const TIME: [f64; 10] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2.5, 3.5, 1.5, 4.5];
const EVENT: [i32; 10] = [1, 0, 2, 1, 0, 0, 1, 0, 1, 0];
const WEIGHT: [f64; 10] = [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 0.5, 0.5];
const EXPOSED: [bool; 10] = [
    true, true, true, true, false, false, false, false, false, false,
];
const FAMILY: [u32; 10] = [0, 1, 2, 3, 4, 5, 6, 6, 7, 8];
const SEX: [&str; 10] = ["m", "f", "m", "f", "m", "f", "m", "f", "m", "f"];

fn frame() -> RecordBatch {
    let family: Vec<i32> = FAMILY.iter().map(|&f| f.cast_signed()).collect();
    RecordBatch::try_from_iter(vec![
        (
            "time",
            Arc::new(Float64Array::from(TIME.to_vec())) as ArrayRef,
        ),
        ("event", Arc::new(Int32Array::from(EVENT.to_vec()))),
        ("weight", Arc::new(Float64Array::from(WEIGHT.to_vec()))),
        ("exposed", Arc::new(BooleanArray::from(EXPOSED.to_vec()))),
        ("family", Arc::new(Int32Array::from(family))),
        ("sex", Arc::new(StringArray::from(SEX.to_vec()))),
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

fn list(batch: &RecordBatch, name: &str, row: usize) -> Vec<f64> {
    let column = batch.column_by_name(name).unwrap();
    let values = column
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap()
        .value(row);
    values
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .values()
        .to_vec()
}

/// The draws of the estimator on the frame, with strata f = 0 and m = 1.
fn direct(seed: u64) -> (Vec<Option<f64>>, Vec<Option<f64>>) {
    let data = SurvData::builder(&TIME, &EVENT)
        .n_codes(2)
        .cluster(&FAMILY)
        .weights(CaseWeights::new(&WEIGHT).unwrap())
        .build()
        .unwrap();
    let stratum: Vec<u32> = SEX.iter().map(|&s| u32::from(s == "m")).collect();
    let draws = stratum_weight_bootstrap(
        &data,
        &EXPOSED,
        &stratum,
        &[2.0, 4.0, 10.0],
        1,
        Bootstrap::new(40, Seed(seed)),
        &StratumWeightOptions::new(15),
    )
    .unwrap();
    (draws.fixed().to_vec(), draws.recomputed().to_vec())
}

#[test]
fn the_draws_are_the_estimators_and_the_estimate_the_risk_differences() {
    let result = call(
        "weights_recomputed",
        &frame(),
        &format!("{PARAMS}draws = true\n"),
    )
    .unwrap();
    let (fixed, recomputed) = direct(3);
    for age in 0..2 {
        let column = |draws: &[Option<f64>]| -> Vec<f64> {
            (0..40).filter_map(|r| draws[r * 3 + age]).collect()
        };
        assert_eq!(list(&result, "fixed_draws", age), column(&fixed));
        assert_eq!(list(&result, "recomputed_draws", age), column(&recomputed));
    }
    let difference = call(
        "risk_difference",
        &frame(),
        "ages = [2.0, 4.0, 10.0]\ncause = 1\nreplicates = 0\nseed = 3\nlevel = 0.95\n",
    )
    .unwrap();
    assert_eq!(floats(&result, "estimate"), floats(&difference, "estimate"));
    assert_eq!(floats(&result, "horizon"), floats(&difference, "horizon"));
}

#[test]
fn past_the_horizon_there_is_no_interval() {
    let result = call("weights_recomputed", &frame(), PARAMS).unwrap();
    let estimate = floats(&result, "estimate");
    assert!(estimate[0].is_some() && estimate[2].is_none());
    for name in ["fixed_lower", "recomputed_upper", "fixed_se"] {
        let values = floats(&result, name);
        assert!(values[0].is_some(), "{name}");
        assert!(values[2].is_none(), "{name}");
    }
    let replicates = result.column_by_name("replicates").unwrap();
    let replicates = replicates.as_any().downcast_ref::<Int64Array>().unwrap();
    assert_eq!(replicates.value(0), 40);
}

#[test]
fn a_slice_names_the_seed_of_the_draw() {
    let result = call(
        "weights_recomputed",
        &frame(),
        &format!("{PARAMS}draws = true\nslice = \"reweighted\"\n"),
    )
    .unwrap();
    let (fixed, _) = direct(slice_seed(3, "reweighted", 0));
    let expected: Vec<f64> = (0..40).filter_map(|r| fixed[r * 3]).collect();
    assert_eq!(list(&result, "fixed_draws", 0), expected);
}

#[test]
fn what_the_call_refuses() {
    let refused = |batch: &RecordBatch, params: &str| {
        let error = call("weights_recomputed", batch, params).unwrap_err();
        assert_eq!(error.kind, Kind::Input, "{}", error.message);
        error.message
    };
    let batch = frame();
    assert!(refused(&batch, &PARAMS.replace("[\"sex\"]", "[]")).contains("stratum"));
    assert!(refused(&batch, &PARAMS.replace("cause = 1", "cause = 0")).contains("cause"));
    assert!(refused(&batch, &PARAMS.replace("[\"sex\"]", "[\"region\"]")).contains("region"));
    assert!(refused(&batch, &format!("{PARAMS}places = 30\n")).contains("places"));
}
