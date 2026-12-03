//! The cluster column: integer codes are used as given, and labels are
//! numbered in the order they first appear in the rows, whatever the call.

use std::sync::Arc;

use arrow_array::types::Int32Type;
use arrow_array::{
    ArrayRef, BooleanArray, DictionaryArray, Float64Array, Int32Array, RecordBatch, StringArray,
};
use epistat_bindings::call;

/// The columns of `people`: time, event, exposed, weight and family label.
type People = (Vec<f64>, Vec<i32>, Vec<bool>, Vec<f64>, Vec<String>);

/// Thirty people in families of one to three, the families' labels in an
/// order unlike their order of first appearance.
fn people() -> People {
    let mut time = Vec::new();
    let mut event = Vec::new();
    let mut exposed = Vec::new();
    let mut weight = Vec::new();
    let mut label = Vec::new();
    for i in 0..30_u32 {
        let family = (i * 7) % 13;
        time.push(1.0 + f64::from((i * 5) % 9));
        event.push(i32::from(i % 4 != 0) * i32::from(i % 3 != 2));
        exposed.push(i % 3 == 0);
        weight.push(if i % 3 == 0 { 1.0 } else { 0.5 });
        label.push(format!("household-{}", 40 - family));
    }
    (time, event, exposed, weight, label)
}

/// The codes of `labels` in the order they first appear.
fn first_seen(labels: &[String]) -> Vec<i32> {
    let mut seen: Vec<&String> = Vec::new();
    labels
        .iter()
        .map(|label| {
            let at = seen.iter().position(|s| *s == label).unwrap_or_else(|| {
                seen.push(label);
                seen.len() - 1
            });
            i32::try_from(at).unwrap()
        })
        .collect()
}

fn frame(family: ArrayRef) -> RecordBatch {
    let (time, event, exposed, weight, _) = people();
    let pay: Vec<f64> = time.iter().map(|t| t * 1000.0).collect();
    let age: Vec<f64> = vec![20.0; time.len()];
    RecordBatch::try_from_iter(vec![
        ("time", Arc::new(Float64Array::from(time)) as ArrayRef),
        ("event", Arc::new(Int32Array::from(event))),
        ("exposed", Arc::new(BooleanArray::from(exposed))),
        ("weight", Arc::new(Float64Array::from(weight))),
        ("pay", Arc::new(Float64Array::from(pay))),
        ("age", Arc::new(Float64Array::from(age))),
        ("family", family),
    ])
    .unwrap()
}

const CALLS: [(&str, &str); 3] = [
    (
        "risk_difference",
        "ages = [3.0, 6.0]\ncause = 1\nreplicates = 25\nseed = 3\nlevel = 0.9\ndraws = true\n",
    ),
    (
        "risk_ratio",
        "ages = [3.0, 6.0]\ncause = 1\nreplicates = 25\nseed = 3\nlevel = 0.9\ndraws = true\n",
    ),
    (
        "mean_difference",
        "values = [\"pay\"]\nages = [20.0]\nreplicates = 25\nseed = 3\nlevel = 0.9\ndraws = true\n",
    ),
];

#[test]
fn labels_are_the_codes_of_their_first_appearance() {
    let (.., label) = people();
    let codes = frame(Arc::new(Int32Array::from(first_seen(&label))));
    let text = frame(Arc::new(StringArray::from(label.clone())));
    // A factor whose levels are in another order is read by its labels.
    let mut levels: Vec<&str> = label.iter().map(String::as_str).collect();
    levels.sort_unstable();
    levels.dedup();
    levels.reverse();
    let keys: Vec<i32> = label
        .iter()
        .map(|l| i32::try_from(levels.iter().position(|v| v == l).unwrap()).unwrap())
        .collect();
    let factor = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(keys),
        Arc::new(StringArray::from(levels)),
    )
    .unwrap();
    let factor = frame(Arc::new(factor));
    for (kind, params) in CALLS {
        let expected = call(kind, &codes, params).unwrap();
        assert_eq!(call(kind, &text, params).unwrap(), expected, "{kind}, text");
        assert_eq!(
            call(kind, &factor, params).unwrap(),
            expected,
            "{kind}, factor"
        );
    }
}

#[test]
fn integer_codes_are_used_as_given() {
    let (.., label) = people();
    let seen = first_seen(&label);
    // The same partition coded in reverse: the draws move.
    let reversed: Vec<i32> = seen.iter().map(|c| 12 - c).collect();
    let (kind, params) = CALLS[0];
    let a = call(kind, &frame(Arc::new(Int32Array::from(seen))), params).unwrap();
    let b = call(kind, &frame(Arc::new(Int32Array::from(reversed))), params).unwrap();
    assert_eq!(a.column_by_name("estimate"), b.column_by_name("estimate"));
    assert_ne!(a.column_by_name("draws"), b.column_by_name("draws"));
}

#[test]
fn a_cluster_column_of_another_type_is_refused() {
    let flags = frame(Arc::new(BooleanArray::from(vec![true; 30])));
    let error = call("risk_difference", &flags, CALLS[0].1).unwrap_err();
    assert!(error.message.contains("column family"), "{}", error.message);
}
