//! The Kitagawa call: its point against the decomposition by hand, the
//! clusters it draws, and what it refuses.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
};
use epistat_bindings::{Kind, call};

/// Two levels: the exposed are 3 at `short` with mean 2/3 and 1 at `long`
/// with mean 0; the comparators 1 at `short` with mean 1 and 3 at `long`
/// with mean 1/3. One comparator family holds a third level alone.
fn people(extra: &[(Option<f64>, Option<&'static str>, bool, i32)]) -> RecordBatch {
    let mut rows: Vec<(Option<f64>, Option<&'static str>, bool, i32)> = vec![
        (Some(1.0), Some("short"), true, 0),
        (Some(1.0), Some("short"), true, 0),
        (Some(0.0), Some("short"), true, 1),
        (Some(0.0), Some("long"), true, 2),
        (Some(1.0), Some("short"), false, 3),
        (Some(1.0), Some("long"), false, 4),
        (Some(0.0), Some("long"), false, 4),
        (Some(0.0), Some("long"), false, 5),
        (Some(1.0), Some("rare"), false, 6),
    ];
    rows.extend_from_slice(extra);
    let column = |values: ArrayRef| values;
    RecordBatch::try_from_iter(vec![
        (
            "value",
            column(Arc::new(Float64Array::from(
                rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            ))),
        ),
        (
            "school",
            column(Arc::new(StringArray::from(
                rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            ))),
        ),
        (
            "exposed",
            column(Arc::new(BooleanArray::from(
                rows.iter().map(|r| r.2).collect::<Vec<_>>(),
            ))),
        ),
        (
            "family",
            column(Arc::new(Int32Array::from(
                rows.iter().map(|r| r.3).collect::<Vec<_>>(),
            ))),
        ),
    ])
    .unwrap()
}

const PARAMS: &str =
    "value = \"value\"\nby = \"school\"\nreplicates = 200\nseed = 5\nlevel = 0.95\n";

fn floats(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
    let column = batch.column_by_name(name).unwrap();
    let values = column.as_any().downcast_ref::<Float64Array>().unwrap();
    values.iter().collect()
}

fn ints(batch: &RecordBatch, name: &str) -> Vec<i64> {
    let column = batch.column_by_name(name).unwrap();
    let values = column.as_any().downcast_ref::<Int64Array>().unwrap();
    values.values().to_vec()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

#[test]
fn the_point_splits_the_gap_as_by_hand() {
    let result = call("kitagawa", &people(&[]), PARAMS).unwrap();
    assert_eq!(result.num_rows(), 2);
    // Exposed mean 1/2; comparators 3/5 with the rare level.
    let gap = floats(&result, "gap")[0].unwrap();
    assert!(close(gap, 0.5 - 0.6));
    // At the comparators' means: (3/4 - 1/5) * 1 + (1/4 - 3/5) * 1/3.
    let composition = floats(&result, "composition");
    assert!(close(composition[0].unwrap(), 0.55 - 0.35 / 3.0));
    // At the exposed means: (3/4 - 1/5) * 2/3 + (1/4 - 3/5) * 0.
    assert!(close(composition[1].unwrap(), 0.55 * 2.0 / 3.0));
    let (rate, unmatched) = (floats(&result, "rate"), floats(&result, "unmatched"));
    for ((c, r), u) in composition.iter().zip(&rate).zip(&unmatched) {
        assert!(close(c.unwrap() + r.unwrap() + u.unwrap(), gap));
    }
    assert_eq!(ints(&result, "levels"), [2, 2]);
    assert_eq!(ints(&result, "unmatched_levels"), [1, 1]);
    assert_eq!(ints(&result, "n_exposed"), [4, 4]);
    assert_eq!(ints(&result, "n_comparator"), [5, 5]);
    assert!(ints(&result, "replicates")[0] > 100);
    let (lower, upper) = (floats(&result, "gap_lower"), floats(&result, "gap_upper"));
    assert!(lower[0].unwrap() <= gap && gap <= upper[0].unwrap());
}

#[test]
fn a_family_without_a_row_used_is_not_drawn() {
    let plain = call("kitagawa", &people(&[]), PARAMS).unwrap();
    let missing = people(&[(None, Some("short"), true, 7), (Some(1.0), None, false, 8)]);
    let with_missing = call("kitagawa", &missing, PARAMS).unwrap();
    for column in ["gap_lower", "gap_upper", "composition_lower", "rate_upper"] {
        assert_eq!(floats(&plain, column), floats(&with_missing, column));
    }
    assert_eq!(ints(&plain, "dropped"), [0, 0]);
    assert_eq!(ints(&with_missing, "dropped"), [2, 2]);
    assert_eq!(ints(&with_missing, "n_exposed"), [4, 4]);
}

#[test]
fn without_replicates_the_intervals_are_null_and_an_empty_arm_gives_no_row() {
    let result = call("kitagawa", &people(&[]), &PARAMS.replace("200", "0")).unwrap();
    assert_eq!(floats(&result, "gap_lower"), [None, None]);
    assert_eq!(ints(&result, "replicates"), [0, 0]);
    let mut params = PARAMS.replace("200", "0");
    params.push_str("slice = \"s\"\n");
    let exposed_only = people(&[]).slice(0, 4);
    let result = call("kitagawa", &exposed_only, &params).unwrap();
    assert_eq!(result.num_rows(), 0);
    assert_eq!(result.num_columns(), 18);
}

#[test]
fn refusals_name_the_parameter() {
    let frame = people(&[]);
    let refused = |params: &str| {
        let error = call("kitagawa", &frame, params).unwrap_err();
        assert_eq!(error.kind, Kind::Input);
        error.message
    };
    let message = refused(&PARAMS.replace("0.95", "95"));
    assert!(message.contains("parameter level"), "{message}");
    let message = refused(&format!("{PARAMS}places = 40\n"));
    assert!(message.contains("parameter places"), "{message}");
    let message = refused(&format!("{PARAMS}cancellation = -1.0\n"));
    assert!(message.contains("parameter cancellation"), "{message}");
    let message = refused(&PARAMS.replace("school", "class"));
    assert!(message.contains("class"), "{message}");
}
