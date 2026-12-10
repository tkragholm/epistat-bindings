//! The mean_difference call: its estimates against hand computation, its
//! draws against the estimator run directly, the sum over the ages, and the
//! rows whose value is not observed.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, ListArray, RecordBatch,
    StringArray,
};
use epistat_bindings::call;
use epistat_bindings::seed::slice_seed;
use epistat_core::Seed;
use epistat_inference::bootstrap::weighted::{ArmRows, mean_differences};
use epistat_rng::replicate_seed;

const PARAMS: &str = "values = [\"pay\"]\nages = [20.0, 21.0]\nreplicates = 30\nseed = 9\nlevel = 0.9\nslice = \"m\"\ndraws = true\n";

/// Twelve people in six families at ages 20 and 21: every third exposed,
/// comparators weighted 0.5, and the pay of the last person at 21 not
/// observed.
fn frame() -> RecordBatch {
    let n = 24_usize;
    let age: Vec<f64> = (0..n).map(|i| if i < 12 { 20.0 } else { 21.0 }).collect();
    let person: Vec<usize> = (0..n).map(|i| i % 12).collect();
    let exposed: Vec<bool> = person.iter().map(|p| p % 3 == 0).collect();
    let weight: Vec<f64> = exposed.iter().map(|&e| if e { 1.0 } else { 0.5 }).collect();
    let family: Vec<i32> = person
        .iter()
        .map(|&p| i32::try_from(p / 2).unwrap())
        .collect();
    let pay: Vec<Option<f64>> = (0..n)
        .map(|i| (i != n - 1).then(|| f64::from(u32::try_from((i * 7) % 11).unwrap())))
        .collect();
    RecordBatch::try_from_iter(vec![
        ("pay", Arc::new(Float64Array::from(pay)) as ArrayRef),
        ("age", Arc::new(Float64Array::from(age))),
        ("weight", Arc::new(Float64Array::from(weight))),
        ("exposed", Arc::new(BooleanArray::from(exposed))),
        ("family", Arc::new(Int32Array::from(family))),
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

fn ints(batch: &RecordBatch, name: &str) -> Vec<Option<i64>> {
    batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .iter()
        .collect()
}

fn draws(batch: &RecordBatch, row: usize) -> Vec<f64> {
    batch
        .column_by_name("draws")
        .unwrap()
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap()
        .value(row)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .values()
        .to_vec()
}

fn weighted_mean(rows: &[(f64, f64)]) -> f64 {
    let total: f64 = rows.iter().map(|r| r.1).sum();
    rows.iter().map(|r| r.0 * r.1).sum::<f64>() / total
}

#[test]
fn the_means_and_their_draws_are_those_of_the_estimator() {
    let batch = frame();
    let result = call("mean_difference", &batch, PARAMS).unwrap();
    let statistic: Vec<&str> = result
        .column_by_name("statistic")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .iter()
        .flatten()
        .collect();
    assert_eq!(statistic, ["mean", "mean"]);
    // At 20, by hand.
    let pay = |i: usize| f64::from(u32::try_from((i * 7) % 11).unwrap());
    let on: Vec<(f64, f64)> = (0..12)
        .filter(|i| i % 3 == 0)
        .map(|i| (pay(i), 1.0))
        .collect();
    let off: Vec<(f64, f64)> = (0..12)
        .filter(|i| i % 3 != 0)
        .map(|i| (pay(i), 0.5))
        .collect();
    let estimate = floats(&result, "estimate");
    assert!((estimate[0].unwrap() - (weighted_mean(&on) - weighted_mean(&off))).abs() < 1e-12);
    // The unobserved pay leaves one comparator out at 21.
    assert_eq!(ints(&result, "n_comparator"), [Some(8), Some(7)]);
    // The draws, from the estimator with the replicate seeds of the slice.
    let weight: Vec<f64> = floats(&batch, "weight").into_iter().flatten().collect();
    let exposed: Vec<bool> = (0..24).map(|i| (i % 12) % 3 == 0).collect();
    let family: Vec<u32> = (0..24)
        .map(|i| u32::try_from((i % 12) / 2).unwrap())
        .collect();
    let value: Vec<f64> = floats(&batch, "pay")
        .into_iter()
        .map(|v| v.unwrap_or(f64::NAN))
        .collect();
    let base = Seed(slice_seed(9, "m", 0));
    let seeds: Vec<Seed> = (0..30).map(|r| replicate_seed(base, r)).collect();
    let windows: [&[u32]; 2] = [
        &(0..12).collect::<Vec<u32>>(),
        &(12..24).collect::<Vec<u32>>(),
    ];
    let direct = mean_differences(
        &ArmRows::new(&weight, &family, &exposed).unwrap(),
        &[&value],
        &windows,
        &seeds,
    )
    .unwrap();
    for (row, statistic) in direct.iter().enumerate() {
        assert_eq!(draws(&result, row), statistic.defined().collect::<Vec<_>>());
    }
}

#[test]
fn the_sum_over_the_ages_sums_the_draws_and_quantiles_follow_each_mean() {
    let batch = frame();
    let plain = call("mean_difference", &batch, PARAMS).unwrap();
    let result = call(
        "mean_difference",
        &batch,
        &format!("{PARAMS}cumulative = true\nquantiles = [0.5]\n"),
    )
    .unwrap();
    let probability = floats(&result, "probability");
    assert_eq!(probability, [None, Some(0.5), None, Some(0.5), None]);
    let estimate = floats(&result, "estimate");
    assert_eq!(
        estimate[4],
        Some(estimate[0].unwrap() + estimate[2].unwrap())
    );
    assert_eq!(ints(&result, "ages")[4], Some(2));
    assert!(floats(&result, "age")[4].is_none());
    let summed: Vec<f64> = draws(&plain, 0)
        .iter()
        .zip(draws(&plain, 1))
        .map(|(a, b)| a + b)
        .collect();
    assert_eq!(draws(&result, 4), summed);
    // The median of the exposed at 20: pay 0, 10, 9, 8 at weight 1.
    assert_eq!(floats(&result, "exposed")[1], Some(8.0));
}

#[test]
fn a_column_that_is_not_a_value_may_not_hold_a_null() {
    let batch = frame();
    let schema = batch.schema();
    let mut columns: Vec<(&str, ArrayRef)> = schema
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .zip(batch.columns().iter().cloned())
        .collect();
    columns[2].1 = Arc::new(Float64Array::from(vec![None; 24]));
    let broken = RecordBatch::try_from_iter(columns).unwrap();
    let error = call("mean_difference", &broken, PARAMS).unwrap_err();
    assert!(error.message.contains("column weight"), "{}", error.message);
    let error = call(
        "mean_difference",
        &batch,
        &PARAMS.replace("ages = [20.0, 21.0]", "ages = [20.0, 20.0]"),
    )
    .unwrap_err();
    assert!(error.message.contains("named twice"), "{}", error.message);
    assert!(broken.column(2).is_null(0));
}

#[test]
fn a_subgroup_axis_adds_a_cell_per_level_on_the_same_draw() {
    let batch = frame();
    let schema = batch.schema();
    let mut columns: Vec<(&str, ArrayRef)> = schema
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .zip(batch.columns().iter().cloned())
        .collect();
    let half: Vec<&str> = (0..24)
        .map(|i| if (i % 12) < 6 { "a" } else { "b" })
        .collect();
    columns.push(("half", Arc::new(StringArray::from(half))));
    let with_half = RecordBatch::try_from_iter(columns).unwrap();
    let plain = call("mean_difference", &batch, PARAMS).unwrap();
    let result = call(
        "mean_difference",
        &with_half,
        &format!("{PARAMS}by = [\"half\"]\n"),
    )
    .unwrap();
    let text = |name: &str| -> Vec<String> {
        result
            .column_by_name(name)
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .iter()
            .map(|v| v.unwrap().to_owned())
            .collect()
    };
    assert_eq!(
        text("axis"),
        ["overall", "overall", "half", "half", "half", "half"]
    );
    assert_eq!(text("level"), ["overall", "overall", "a", "a", "b", "b"]);
    // The whole frame's rows as without the axis.
    assert_eq!(
        floats(&result, "estimate")[..2],
        floats(&plain, "estimate")[..]
    );
    assert_eq!(draws(&result, 0), draws(&plain, 0));
    // A level's mean is that of its own rows.
    let pay = |i: usize| f64::from(u32::try_from((i * 7) % 11).unwrap());
    let on: Vec<(f64, f64)> = (0..6)
        .filter(|i| i % 3 == 0)
        .map(|i| (pay(i), 1.0))
        .collect();
    let off: Vec<(f64, f64)> = (0..6)
        .filter(|i| i % 3 != 0)
        .map(|i| (pay(i), 0.5))
        .collect();
    let estimate = floats(&result, "estimate")[2].unwrap();
    assert!((estimate - (weighted_mean(&on) - weighted_mean(&off))).abs() < 1e-12);
    // Without ages a cell is one window of all its rows.
    let pooled = call(
        "mean_difference",
        &with_half,
        &PARAMS.replace(
            "ages = [20.0, 21.0]\n",
            "by = [\"half\"]\noverall = false\n",
        ),
    )
    .unwrap();
    assert_eq!(pooled.num_rows(), 2);
    assert!(floats(&pooled, "age").iter().all(Option::is_none));
    assert_eq!(ints(&pooled, "n_exposed"), [Some(4), Some(4)]);
}

/// The frame with the parts of `pay`: `pay_zero`, 1 where pay is 0, and
/// `pay_positive`, pay where it is above 0.
fn with_parts() -> RecordBatch {
    let batch = frame();
    let pay = floats(&batch, "pay");
    let zero: Vec<Option<f64>> = pay
        .iter()
        .map(|p| p.map(|p| if p <= 0.0 { 1.0 } else { 0.0 }))
        .collect();
    let positive: Vec<Option<f64>> = pay.iter().map(|p| p.filter(|&p| p > 0.0)).collect();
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
    columns.push(("pay_zero".into(), Arc::new(Float64Array::from(zero))));
    columns.push((
        "pay_positive".into(),
        Arc::new(Float64Array::from(positive)),
    ));
    RecordBatch::try_from_iter(columns).unwrap()
}

#[test]
fn the_margins_split_the_mean_difference_into_its_parts() {
    let batch = with_parts();
    let params = PARAMS.replace(
        "values = [\"pay\"]",
        "values = [\"pay_zero\", \"pay\", \"pay_positive\"]\nmargins = \"pay\"",
    );
    let result = call("mean_difference", &batch, &params).unwrap();
    let texts = |name: &str| -> Vec<String> {
        result
            .column_by_name(name)
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .iter()
            .map(|v| v.unwrap().to_owned())
            .collect()
    };
    let (value, statistic) = (texts("value"), texts("statistic"));
    // Three values at two ages, then two parts at each age.
    assert_eq!(result.num_rows(), 10);
    assert_eq!(value[6..], ["pay"; 4]);
    assert_eq!(
        statistic[6..],
        ["extensive", "intensive", "extensive", "intensive"]
    );
    let estimate = floats(&result, "estimate");
    let (lower, upper) = (floats(&result, "lower"), floats(&result, "upper"));
    let (exposed, comparator) = (floats(&result, "exposed"), floats(&result, "comparator"));
    let replicates = ints(&result, "replicates");
    for age in 0..2 {
        let (zero, positive) = (age, 4 + age);
        let (extensive, intensive) = (6 + 2 * age, 7 + 2 * age);
        let factor = -comparator[positive].unwrap();
        assert_eq!(estimate[extensive], Some(estimate[zero].unwrap() * factor));
        let bounds = [lower[zero].unwrap() * factor, upper[zero].unwrap() * factor];
        assert_eq!(lower[extensive], Some(bounds[0].min(bounds[1])));
        assert_eq!(upper[extensive], Some(bounds[0].max(bounds[1])));
        assert_eq!(replicates[extensive], replicates[zero]);
        let factor = 1.0 - exposed[zero].unwrap();
        assert_eq!(
            estimate[intensive],
            Some(estimate[positive].unwrap() * factor)
        );
        assert_eq!(lower[intensive], Some(lower[positive].unwrap() * factor));
        // The parts add up to the mean difference.
        let total = estimate[extensive].unwrap() + estimate[intensive].unwrap();
        assert!((total - estimate[2 + age].unwrap()).abs() < 1e-9);
        assert_eq!(exposed[extensive], None);
        assert_eq!(
            ints(&result, "n_exposed")[extensive],
            ints(&result, "n_exposed")[zero]
        );
    }
    let draws = result
        .column_by_name("draws")
        .unwrap()
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap()
        .clone();
    assert!(
        (6..10).all(|row| draws.is_null(row)),
        "no draws of their own"
    );
}

#[test]
fn the_margins_need_both_part_columns_among_the_values() {
    let params = PARAMS.replace(
        "values = [\"pay\"]",
        "values = [\"pay\", \"pay_zero\"]\nmargins = \"pay\"",
    );
    let error = call("mean_difference", &with_parts(), &params).unwrap_err();
    assert!(error.message.contains("pay_positive"), "{}", error.message);
}
