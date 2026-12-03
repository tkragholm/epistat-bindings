//! The e_value call: the E-values of VanderWeele and Ding by their formula,
//! the interval's E-value from the limit nearer one, and the complement
//! ratio of a common outcome.

use std::sync::Arc;

use arrow_array::{Array, ArrayRef, Float64Array, RecordBatch, StringArray};
use epistat_bindings::call;
use epistat_bindings::e_value::{e_value, e_value_limit};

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

fn by_formula(ratio: f64) -> f64 {
    let rr = if ratio < 1.0 { 1.0 / ratio } else { ratio };
    rr + (rr * (rr - 1.0)).sqrt()
}

#[test]
fn the_e_values_follow_the_formula() {
    for ratio in [1.0, 1.3, 2.0, 4.5, 0.8, 0.25] {
        let e = e_value(ratio).unwrap();
        assert!((e - by_formula(ratio)).abs() <= 1e-12 * e, "{ratio}");
    }
    assert_eq!(e_value(0.0), None);
    assert_eq!(e_value(f64::NAN), None);
    assert_eq!(e_value_limit(0.9, 1.4), Some(1.0));
    assert_eq!(e_value_limit(1.2, 2.0), e_value(1.2));
    assert_eq!(e_value_limit(0.3, 0.7), e_value(0.7));
    // A percentile interval need not hold its estimate.
    assert_eq!(e_value_limit(0.0, 0.5), e_value(0.5));
}

#[test]
fn a_frame_of_ratios_gives_a_row_each_at_the_ages_asked_for() {
    let frame = RecordBatch::try_from_iter(vec![
        (
            "level",
            Arc::new(StringArray::from(vec!["a", "a", "b"])) as ArrayRef,
        ),
        ("age", Arc::new(Float64Array::from(vec![3.0, 5.0, 5.0]))),
        (
            "ratio",
            Arc::new(Float64Array::from(vec![Some(1.5), Some(2.0), None])),
        ),
        (
            "ratio_lower",
            Arc::new(Float64Array::from(vec![Some(1.1), Some(0.9), None])),
        ),
        (
            "ratio_upper",
            Arc::new(Float64Array::from(vec![Some(2.0), Some(3.0), None])),
        ),
        ("exposed", Arc::new(Float64Array::from(vec![0.6, 0.8, 0.0]))),
        (
            "comparator",
            Arc::new(Float64Array::from(vec![0.4, 0.4, 0.0])),
        ),
    ])
    .unwrap();
    let result = call("e_value", &frame, "ages = [5.0]\n").unwrap();
    assert_eq!(result.num_rows(), 2);
    assert_eq!(floats(&result, "e_value"), [e_value(2.0), None]);
    assert_eq!(floats(&result, "e_value_limit"), [Some(1.0), None]);
    let complement = floats(&result, "complement_ratio")[0].unwrap();
    assert!((complement - 0.2 / 0.6).abs() < 1e-15);
    assert_eq!(
        floats(&result, "e_value_complement")[0],
        e_value(complement)
    );
    let level = result.column_by_name("level").unwrap();
    assert_eq!(level.len(), 2);
    let all = call("e_value", &frame, "").unwrap();
    assert_eq!(all.num_rows(), 3);
    let error = call(
        "e_value",
        &frame.project(&[2, 3, 4]).unwrap(),
        "ages = [5.0]\n",
    )
    .unwrap_err();
    assert!(error.message.contains("no column age"), "{}", error.message);
}
