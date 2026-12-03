//! The negative control call: its levels, pools and contrasts by hand, the
//! rows it uses, and what it refuses.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
};
use epistat_bindings::{Kind, call};

/// One stratum: exposed at levels a (values 1, 1, 0), b (0, 0) and c (1),
/// and six comparators with mean 1/2; a second stratum holds comparators
/// only, and one person has no value.
fn people() -> RecordBatch {
    let rows: Vec<(Option<f64>, Option<&str>, bool, &str)> = vec![
        (Some(1.0), Some("a"), true, "s"),
        (Some(1.0), Some("a"), true, "s"),
        (Some(0.0), Some("a"), true, "s"),
        (Some(0.0), Some("b"), true, "s"),
        (Some(0.0), Some("b"), true, "s"),
        (Some(1.0), Some("c"), true, "s"),
        (None, Some("c"), true, "s"),
        (Some(1.0), None, false, "s"),
        (Some(1.0), None, false, "s"),
        (Some(1.0), None, false, "s"),
        (Some(0.0), None, false, "s"),
        (Some(0.0), None, false, "s"),
        (Some(0.0), None, false, "s"),
        (Some(1.0), None, false, "t"),
        (Some(1.0), None, false, "t"),
    ];
    let column = |values: ArrayRef| values;
    let n = i32::try_from(rows.len()).unwrap();
    RecordBatch::try_from_iter(vec![
        (
            "value",
            column(Arc::new(Float64Array::from(
                rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            ))),
        ),
        (
            "group",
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
            column(Arc::new(Int32Array::from_iter_values(0..n))),
        ),
        (
            "stratum",
            column(Arc::new(StringArray::from(
                rows.iter().map(|r| r.3).collect::<Vec<_>>(),
            ))),
        ),
    ])
    .unwrap()
}

const PARAMS: &str = "value = \"value\"\nby = \"group\"\nstratum = [\"stratum\"]\n\
                      shares = { a = 0.5, b = 0.25, d = 0.25 }\n\
                      pools = [{ name = \"ab\", levels = [\"a\", \"b\"] }, \
                               { name = \"cd\", levels = [\"c\", \"d\"] }]\n\
                      contrasts = [{ name = \"ab_minus_cd\", first = \"ab\", second = \"cd\" }]\n\
                      replicates = 50\nseed = 2\nlevel = 0.95\n";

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

fn texts(batch: &RecordBatch, name: &str) -> Vec<String> {
    let column = batch.column_by_name(name).unwrap();
    let values = column.as_any().downcast_ref::<StringArray>().unwrap();
    values.iter().map(|v| v.unwrap().to_owned()).collect()
}

fn close(a: Option<f64>, b: f64) -> bool {
    a.is_some_and(|a| (a - b).abs() < 1e-12)
}

#[test]
fn the_levels_pools_and_contrast_are_as_by_hand() {
    let result = call("negative_control", &people(), PARAMS).unwrap();
    assert_eq!(
        texts(&result, "scope"),
        ["a", "b", "c", "standardised", "ab", "cd", "ab_minus_cd"]
    );
    assert_eq!(
        texts(&result, "kind"),
        [
            "level", "level", "level", "pool", "pool", "pool", "contrast"
        ]
    );
    let difference = floats(&result, "difference");
    let (a, b, c) = (2.0 / 3.0 - 0.5, -0.5, 0.5);
    assert!(close(difference[0], a));
    assert!(close(difference[1], b));
    assert!(close(difference[2], c));
    // c has share 0, so every pool holding it alone is undefined.
    assert!(close(difference[3], (0.5 * a + 0.25 * b) / 0.75));
    assert!(close(difference[4], (0.5 * a + 0.25 * b) / 0.75));
    assert_eq!(difference[5], None);
    assert_eq!(difference[6], None);
    // The stratum with comparators only and the person without a value are
    // not used.
    assert_eq!(ints(&result, "n_exposed"), [3, 2, 1, 6, 5, 1, 6]);
    assert_eq!(ints(&result, "n_comparator"), [6, 6, 6, 6, 6, 6, 6]);
    let reference = floats(&result, "reference_share");
    assert!(close(reference[0], 0.5 / 0.75));
    assert_eq!(reference[3], None);
    let unsupported = floats(&result, "unsupported_share");
    assert!(close(unsupported[3], 0.25));
    // The pool of c and d holds none of its own mix.
    assert!(close(unsupported[5], 1.0));
    assert_eq!(floats(&result, "lower")[5], None);
    assert_eq!(ints(&result, "replicates")[5], 0);
}

#[test]
fn a_frame_with_one_arm_gives_no_rows() {
    let exposed_only = people().slice(0, 7);
    let result = call("negative_control", &exposed_only, PARAMS).unwrap();
    assert_eq!(result.num_rows(), 0);
}

#[test]
fn refusals_name_the_parameter() {
    let frame = people();
    let refused = |params: &str| {
        let error = call("negative_control", &frame, params).unwrap_err();
        assert_eq!(error.kind, Kind::Input);
        error.message
    };
    let message = refused(&PARAMS.replace("second = \"cd\"", "second = \"ef\""));
    assert!(message.contains("is not a pool"), "{message}");
    let message = refused(&PARAMS.replace("name = \"cd\"", "name = \"standardised\""));
    assert!(message.contains("named twice"), "{message}");
    let message = refused(&PARAMS.replace("b = 0.25", "b = -0.25"));
    assert!(message.contains("parameter shares"), "{message}");
}
