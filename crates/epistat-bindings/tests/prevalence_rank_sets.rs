//! The prevalence_rank_sets call: each level's estimate against the mean
//! difference call on the level's rows, and the counts.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
};
use arrow_select::filter::filter_record_batch;
use epistat_bindings::call;

const PARAMS: &str =
    "value = \"state\"\nreplicates = 40\nseed = 4\nlevel = 0.9\nslice = \"p\"\naxis = \"group\"\n";

/// Ninety people in thirty families and three groups, every third exposed,
/// comparators weighted 0.5, in the state on a fixed pattern, and the state
/// not observed for every eleventh.
fn frame() -> RecordBatch {
    let n = 90_usize;
    let state: Vec<Option<bool>> = (0..n)
        .map(|i| (i % 11 != 5).then_some((i * 7) % 5 < 2 + (i % 3) / 2))
        .collect();
    let exposed: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
    let weight: Vec<f64> = exposed.iter().map(|&e| if e { 1.0 } else { 0.5 }).collect();
    let family: Vec<i32> = (0..n).map(|i| i32::try_from(i / 3).unwrap()).collect();
    let group: Vec<&str> = (0..n).map(|i| ["a", "b", "c"][(i / 5) % 3]).collect();
    RecordBatch::try_from_iter(vec![
        ("state", Arc::new(BooleanArray::from(state)) as ArrayRef),
        ("weight", Arc::new(Float64Array::from(weight))),
        ("exposed", Arc::new(BooleanArray::from(exposed))),
        ("family", Arc::new(Int32Array::from(family))),
        ("group", Arc::new(StringArray::from(group))),
    ])
    .unwrap()
}

fn floats(batch: &RecordBatch, name: &str) -> Vec<f64> {
    batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .values()
        .to_vec()
}

#[test]
fn each_level_is_the_mean_difference_on_its_rows_under_one_draw() {
    let batch = frame();
    let result = call("prevalence_rank_sets", &batch, PARAMS).unwrap();
    let levels: Vec<&str> = result
        .column_by_name("level")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .flatten()
        .collect();
    assert_eq!(levels, ["a", "b", "c"]);
    let n_exposed = result
        .column_by_name("n_exposed")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .clone();
    for (k, level) in levels.iter().enumerate() {
        // The level's rows alone, with an age so the mean difference call
        // reads them as one window.
        let keep = BooleanArray::from(
            (0..90)
                .map(|i| ["a", "b", "c"][(i / 5) % 3] == *level)
                .collect::<Vec<_>>(),
        );
        let rows = filter_record_batch(&batch, &keep).unwrap();
        let age = Arc::new(Float64Array::from(vec![1.0; rows.num_rows()])) as ArrayRef;
        let mut columns: Vec<(&str, ArrayRef)> = vec![("age", age)];
        for name in ["state", "weight", "exposed", "family"] {
            columns.push((name, rows.column_by_name(name).unwrap().clone()));
        }
        let level_frame = RecordBatch::try_from_iter(columns).unwrap();
        let means = call(
            "mean_difference",
            &level_frame,
            "values = [\"state\"]\nages = [1.0]\nreplicates = 0\nseed = 4\nlevel = 0.9\n",
        )
        .unwrap();
        assert_eq!(
            floats(&result, "estimate")[k],
            floats(&means, "estimate")[0]
        );
        let observed = (0..90)
            .filter(|&i| ["a", "b", "c"][(i / 5) % 3] == *level && i % 3 == 0 && i % 11 != 5)
            .count();
        assert_eq!(usize::try_from(n_exposed.value(k)).unwrap(), observed);
    }
    assert!(floats(&result, "critical")[0] > 0.0);
    assert!(result.column_by_name("age").is_none());
}
