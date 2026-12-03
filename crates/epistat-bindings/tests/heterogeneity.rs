//! The heterogeneity call: its levels' contrasts against the risk ratio call
//! on the same shared draw, and the contrasts of the two levels formed from
//! them draw by draw.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, ListArray, RecordBatch,
    StringArray,
};
use epistat_bindings::call;

const PARAMS: &str =
    "ages = [4.0, 5.0, 6.0]\ncause = 1\nreplicates = 40\nseed = 5\nlevel = 0.9\nslice = \"h\"\n";

/// Sixty people in two groups of alternating fives and twenty families,
/// from a fixed pattern.
fn frame() -> RecordBatch {
    let n: i32 = 60;
    let time: Vec<f64> = (0..n)
        .map(|i| 1.0 + f64::from((i * 37) % 70) / 10.0)
        .collect();
    let event: Vec<i32> = (0..n)
        .map(|i| [1, 0, 2, 1, 1, 0][usize::try_from(i % 6).unwrap()])
        .collect();
    let weight: Vec<f64> = (0..n).map(|i| if i % 4 == 0 { 0.5 } else { 1.0 }).collect();
    let exposed: Vec<bool> = (0..n).map(|i| i % 3 != 0).collect();
    let group: Vec<&str> = (0..n)
        .map(|i| ["a", "b"][usize::try_from((i / 5) % 2).unwrap()])
        .collect();
    let family: Vec<i32> = (0..n).map(|i| i / 3).collect();
    RecordBatch::try_from_iter(vec![
        ("time", Arc::new(Float64Array::from(time)) as ArrayRef),
        ("event", Arc::new(Int32Array::from(event))),
        ("weight", Arc::new(Float64Array::from(weight))),
        ("exposed", Arc::new(BooleanArray::from(exposed))),
        ("family", Arc::new(Int32Array::from(family))),
        ("group", Arc::new(StringArray::from(group))),
    ])
    .unwrap()
}

fn floats(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
    batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .iter()
        .collect()
}

fn lists(batch: &RecordBatch, name: &str) -> Vec<Vec<f64>> {
    let list = batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap()
        .clone();
    (0..list.len())
        .map(|i| {
            list.value(i)
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect()
}

#[test]
fn the_levels_contrasts_are_those_of_the_risk_ratio_on_the_shared_draw() {
    let result = call(
        "heterogeneity",
        &frame(),
        &format!("{PARAMS}axis = \"group\"\nlow = \"a\"\nhigh = \"b\"\ndraws = true\n"),
    )
    .unwrap();
    let ratio = call(
        "risk_ratio",
        &frame(),
        &format!("{PARAMS}by = [\"group\"]\noverall = false\ndraw = \"shared\"\ndraws = true\n"),
    )
    .unwrap();
    assert_eq!(result.num_rows(), 3);
    let (on, off) = (floats(&ratio, "exposed"), floats(&ratio, "comparator"));
    let (on_draws, off_draws) = (
        lists(&ratio, "exposed_draws"),
        lists(&ratio, "comparator_draws"),
    );
    let difference = floats(&result, "difference");
    let differences = lists(&result, "difference_draws");
    for a in 0..3 {
        // Rows 0 to 2 are level a, rows 3 to 5 level b.
        let (low, high) = (a, a + 3);
        let low_gap = on[low].unwrap() - off[low].unwrap();
        let high_gap = on[high].unwrap() - off[high].unwrap();
        assert_eq!(floats(&result, "low_difference")[a], Some(low_gap));
        assert_eq!(floats(&result, "high_difference")[a], Some(high_gap));
        assert_eq!(difference[a], Some(low_gap - high_gap));
        let by_hand: Vec<f64> = (0..40)
            .map(|r| {
                (on_draws[low][r] - off_draws[low][r]) - (on_draws[high][r] - off_draws[high][r])
            })
            .collect();
        assert_eq!(differences[a], by_hand);
        assert_eq!(
            floats(&result, "low_ratio")[a],
            floats(&ratio, "ratio")[low]
        );
        assert_eq!(
            floats(&result, "high_ratio")[a],
            floats(&ratio, "ratio")[high]
        );
    }
    let replicates: Vec<Option<i64>> = result
        .column_by_name("replicates")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .iter()
        .collect();
    assert_eq!(replicates, [Some(40); 3]);
    let p = floats(&result, "difference_p_value");
    assert!(p.iter().all(|p| p.is_some_and(|p| p > 0.0 && p <= 1.0)));
}

#[test]
fn the_ratio_of_ratios_needs_both_ratios_and_one_scale_may_be_asked_for() {
    let result = call(
        "heterogeneity",
        &frame(),
        &format!("{PARAMS}axis = \"group\"\nlow = \"a\"\nhigh = \"b\"\nscales = [\"ratio\"]\n")
            .replace("ages = [4.0, 5.0, 6.0]", "ages = [0.5, 5.0]"),
    )
    .unwrap();
    assert!(result.column_by_name("difference").is_none());
    let ratio = floats(&result, "ratio");
    // Before the first event every incidence is 0, and no ratio is defined.
    assert_eq!(ratio[0], None);
    let (low, high) = (floats(&result, "low_ratio"), floats(&result, "high_ratio"));
    assert_eq!(ratio[1], Some(low[1].unwrap() / high[1].unwrap()));
    assert!(floats(&result, "ratio_lower")[1].is_some());
}

#[test]
fn a_missing_level_gives_null_rows_and_the_levels_must_differ() {
    let result = call(
        "heterogeneity",
        &frame(),
        &format!("{PARAMS}axis = \"group\"\nlow = \"a\"\nhigh = \"z\"\n"),
    )
    .unwrap();
    assert_eq!(result.num_rows(), 3);
    assert!(floats(&result, "difference").iter().all(Option::is_none));
    let error = call(
        "heterogeneity",
        &frame(),
        &format!("{PARAMS}axis = \"group\"\nlow = \"a\"\nhigh = \"a\"\n"),
    )
    .unwrap_err();
    assert!(
        error.message.contains("also the low level"),
        "{}",
        error.message
    );
}
