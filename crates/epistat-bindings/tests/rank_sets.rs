//! The rank_sets call: its sets against the ranking of the risk difference
//! call's draws, and when it gives no row.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, ListArray, RecordBatch,
    StringArray,
};
use epistat_bindings::{Kind, call};
use epistat_core::Level;
use epistat_inference::ranks::ranking;

const PARAMS: &str = "ages = [3.0, 6.0]\ncause = 1\nreplicates = 60\nseed = 11\nlevel = 0.9\n";

/// Ninety people in three groups and thirty families, with times and events
/// from a fixed pattern.
fn frame() -> RecordBatch {
    let n: i32 = 90;
    let time: Vec<f64> = (0..n)
        .map(|i| 1.0 + f64::from((i * 37) % 70) / 10.0)
        .collect();
    let event: Vec<i32> = (0..n)
        .map(|i| [1, 0, 2, 1, 1, 0][usize::try_from(i % 6).unwrap()])
        .collect();
    let exposed: Vec<bool> = (0..n).map(|i| i % 3 != 0).collect();
    let group: Vec<&str> = (0..n)
        .map(|i| ["a", "b", "c"][usize::try_from((i / 3) % 3).unwrap()])
        .collect();
    let family: Vec<i32> = (0..n).map(|i| i / 3).collect();
    RecordBatch::try_from_iter(vec![
        ("time", Arc::new(Float64Array::from(time)) as ArrayRef),
        ("event", Arc::new(Int32Array::from(event))),
        ("exposed", Arc::new(BooleanArray::from(exposed))),
        ("family", Arc::new(Int32Array::from(family))),
        ("group", Arc::new(StringArray::from(group))),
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

fn ints(batch: &RecordBatch, name: &str) -> Vec<i64> {
    let column = batch.column_by_name(name).unwrap();
    column
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .values()
        .to_vec()
}

#[test]
fn the_sets_rank_the_risk_differences_of_one_shared_draw() {
    let batch = frame();
    let ranked = call(
        "rank_sets",
        &batch,
        &format!("{PARAMS}axis = \"group\"\nslice = \"ranks\"\n"),
    )
    .unwrap();
    let differences = call(
        "risk_difference",
        &batch,
        &format!("{PARAMS}by = [\"group\"]\noverall = false\ndraws = true\nslice = \"ranks\"\n"),
    )
    .unwrap();
    let estimates = floats(&differences, "estimate");
    let draws = differences
        .column_by_name("draws")
        .unwrap()
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap()
        .clone();
    assert_eq!(ranked.num_rows(), 6, "three groups at two ages");
    for (a, age) in [3.0, 6.0].into_iter().enumerate() {
        // The risk difference result runs by level, then age.
        let rows: Vec<usize> = (0..3).map(|level| level * 2 + a).collect();
        let theta: Vec<f64> = rows.iter().map(|&r| estimates[r].unwrap()).collect();
        let series: Vec<Vec<f64>> = rows
            .iter()
            .map(|&r| {
                let values = draws.value(r);
                let values = values.as_any().downcast_ref::<Float64Array>().unwrap();
                values.values().to_vec()
            })
            .collect();
        let refs: Vec<&[f64]> = series.iter().map(Vec::as_slice).collect();
        let (critical, expected) = ranking(&theta, &refs, Level::confidence(0.9).unwrap()).unwrap();
        let at: Vec<usize> = (0..ranked.num_rows())
            .filter(|&r| floats(&ranked, "age")[r] == Some(age))
            .collect();
        for (i, &r) in at.iter().enumerate() {
            assert_eq!(floats(&ranked, "estimate")[r], Some(theta[i]));
            assert_eq!(floats(&ranked, "critical")[r], Some(critical));
            assert_eq!(floats(&ranked, "lower")[r], Some(expected[i].interval.0));
            assert_eq!(floats(&ranked, "shrunk")[r], expected[i].shrunk);
            assert_eq!(
                (
                    ints(&ranked, "rank")[r],
                    ints(&ranked, "rank_low")[r],
                    ints(&ranked, "rank_high")[r]
                ),
                (
                    i64::try_from(expected[i].set.rank).unwrap(),
                    i64::try_from(expected[i].set.low).unwrap(),
                    i64::try_from(expected[i].set.high).unwrap()
                )
            );
        }
    }
    assert_eq!(ints(&ranked, "groups"), [3; 6]);
    assert_eq!(
        ints(&ranked, "n_exposed")[0] + ints(&ranked, "n_comparator")[0],
        30
    );
}

#[test]
fn too_few_levels_or_replicates_give_no_row() {
    let batch = frame();
    let few = call(
        "rank_sets",
        &batch,
        &format!(
            "{}axis = \"group\"\n",
            PARAMS.replace("replicates = 60", "replicates = 2")
        ),
    )
    .unwrap();
    assert_eq!(few.num_rows(), 0);
    let one_level = arrow_select::filter::filter_record_batch(
        &batch,
        &BooleanArray::from(
            (0..batch.num_rows())
                .map(|r| Some((r / 3) % 3 == 0))
                .collect::<Vec<_>>(),
        ),
    )
    .unwrap();
    let alone = call(
        "rank_sets",
        &one_level,
        &format!("{PARAMS}axis = \"group\"\n"),
    )
    .unwrap();
    assert_eq!(alone.num_rows(), 0);
    let error = call("rank_sets", &batch, PARAMS).unwrap_err();
    assert_eq!(error.kind, Kind::Input);
    assert!(error.message.contains("axis"), "{}", error.message);
}
