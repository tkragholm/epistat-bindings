//! The risk_ratio call: its arms against the risk difference call on the same
//! draws, and the rule that a ratio needs a positive comparator incidence.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, ListArray, RecordBatch, StringArray,
};
use epistat_bindings::call;

const PARAMS: &str = "ages = [3.0, 5.0, 8.0]\ncause = 1\nreplicates = 40\nseed = 5\nlevel = 0.9\n";

/// Sixty people in two groups and twenty families, from a fixed pattern.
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
        .map(|i| ["a", "b"][usize::try_from(i % 2).unwrap()])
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
    let column = batch.column_by_name(name).unwrap();
    column
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .iter()
        .collect()
}

fn lists(batch: &RecordBatch, name: &str) -> Vec<Option<Vec<f64>>> {
    let column = batch.column_by_name(name).unwrap();
    let list = column.as_any().downcast_ref::<ListArray>().unwrap();
    (0..list.len())
        .map(|i| {
            list.is_valid(i).then(|| {
                list.value(i)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
        })
        .collect()
}

#[test]
fn the_arms_give_the_risk_difference_and_its_draws() {
    for draw in ["shared", "per_cell"] {
        let extra =
            format!("by = [\"group\"]\ndraw = \"{draw}\"\nslice = \"r:{{axis}}\"\ndraws = true\n");
        let ratio = call("risk_ratio", &frame(), &format!("{PARAMS}{extra}")).unwrap();
        let difference = call("risk_difference", &frame(), &format!("{PARAMS}{extra}")).unwrap();
        let (on, off) = (floats(&ratio, "exposed"), floats(&ratio, "comparator"));
        let estimate = floats(&difference, "estimate");
        assert_eq!(ratio.num_rows(), 9);
        assert!(estimate.iter().any(Option::is_some));
        for ((e, c), d) in on.iter().zip(&off).zip(&estimate) {
            assert_eq!(e.zip(*c).map(|(e, c)| e - c), *d, "{draw}");
        }
        assert_eq!(floats(&ratio, "horizon"), floats(&difference, "horizon"));
        let drawn = lists(&difference, "draws");
        let (on_draws, off_draws) = (
            lists(&ratio, "exposed_draws"),
            lists(&ratio, "comparator_draws"),
        );
        for ((e, c), d) in on_draws.iter().zip(&off_draws).zip(&drawn) {
            let from_arms: Vec<f64> = e
                .as_ref()
                .unwrap()
                .iter()
                .zip(c.as_ref().unwrap())
                .map(|(e, c)| e - c)
                .collect();
            assert_eq!(&from_arms, d.as_ref().unwrap(), "{draw}");
        }
    }
}

#[test]
fn a_ratio_needs_a_positive_comparator_incidence() {
    let batch = frame();
    let result = call(
        "risk_ratio",
        &batch,
        "ages = [0.5, 5.0]\ncause = 1\nreplicates = 30\nseed = 2\nlevel = 0.95\ndraws = true\n",
    )
    .unwrap();
    let (on, off, ratio) = (
        floats(&result, "exposed"),
        floats(&result, "comparator"),
        floats(&result, "ratio"),
    );
    // Before the first event both incidences are 0.
    assert_eq!((on[0], off[0], ratio[0]), (Some(0.0), Some(0.0), None));
    assert_eq!(ratio[1], Some(on[1].unwrap() / off[1].unwrap()));
    let draws = lists(&result, "ratio_draws");
    let comparator = lists(&result, "comparator_draws");
    let positive = comparator[1]
        .as_ref()
        .unwrap()
        .iter()
        .filter(|&&c| c > 0.0)
        .count();
    assert_eq!(draws[1].as_ref().unwrap().len(), positive);
    assert_eq!(draws[0].as_deref(), Some(&[][..]));
    assert!(floats(&result, "ratio_lower")[0].is_none());
}
