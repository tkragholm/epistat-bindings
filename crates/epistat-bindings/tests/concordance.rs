//! The concordance and outcome_gap calls: their tables and draws against the
//! estimators run directly, and the rows they leave out.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, ListArray, RecordBatch,
    StringArray,
};
use epistat_bindings::seed::slice_seed;
use epistat_bindings::{Kind, call};
use epistat_core::{Bootstrap, Seed};
use epistat_epi::agreement::{Classification, cluster_bootstrap};
use epistat_inference::bootstrap::cluster_mean_difference;

const PARAMS: &str = "classifications = [\"short\", \"long\"]\nreplicates = 40\nseed = 3\nlevel = 0.9\nslice = \"check\"\ndraws = true\n";

/// Forty people in twenty families: every third a reference case, the short
/// look-back missing every other case and the long one every fourth, a group
/// on the cases only and an outcome missing on every seventh row.
fn frame() -> RecordBatch {
    let n = 40_usize;
    let reference: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
    let short: Vec<bool> = (0..n).map(|i| i % 3 == 0 && i % 2 == 0).collect();
    let long: Vec<bool> = (0..n).map(|i| i % 3 == 0 && i % 4 != 3).collect();
    let family: Vec<i32> = (0..n).map(|i| i32::try_from(i / 2).unwrap()).collect();
    let group: Vec<Option<&str>> = (0..n)
        .map(|i| (i % 3 == 0).then_some(if i % 5 < 2 { "b" } else { "a" }))
        .collect();
    let outcome: Vec<Option<bool>> = (0..n).map(|i| (i % 7 != 0).then_some(i % 2 == 1)).collect();
    RecordBatch::try_from_iter(vec![
        (
            "reference",
            Arc::new(BooleanArray::from(reference)) as ArrayRef,
        ),
        ("short", Arc::new(BooleanArray::from(short))),
        ("long", Arc::new(BooleanArray::from(long))),
        ("family", Arc::new(Int32Array::from(family))),
        ("group", Arc::new(StringArray::from(group))),
        ("outcome", Arc::new(BooleanArray::from(outcome))),
    ])
    .unwrap()
}

fn column<'a, T: 'static>(batch: &'a RecordBatch, name: &str) -> &'a T {
    batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref::<T>()
        .unwrap()
}

fn bools(batch: &RecordBatch, name: &str) -> Vec<bool> {
    column::<BooleanArray>(batch, name)
        .iter()
        .map(|v| v.unwrap_or(false))
        .collect()
}

fn list(batch: &RecordBatch, name: &str, row: usize) -> Vec<f64> {
    column::<ListArray>(batch, name)
        .value(row)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .values()
        .to_vec()
}

#[test]
fn each_slice_is_its_own_bootstrap_of_the_tables() {
    let batch = frame();
    let result = call("concordance", &batch, &format!("{PARAMS}by = \"group\"\n")).unwrap();
    let levels: Vec<&str> = column::<StringArray>(&result, "level")
        .iter()
        .flatten()
        .collect();
    assert_eq!(levels, ["overall", "overall", "a", "a", "b", "b"]);
    // The overall slice, bootstrapped over every family.
    let reference = bools(&batch, "reference");
    let (short, long) = (bools(&batch, "short"), bools(&batch, "long"));
    let family: Vec<u32> = (0..40).map(|i| i / 2).collect();
    let tables = cluster_bootstrap(
        &family,
        &reference,
        &[&short, &long],
        Bootstrap::new(40, Seed(slice_seed(3, "check:overall", 0))),
    )
    .unwrap();
    let tp = column::<Int64Array>(&result, "true_positives");
    let fneg = column::<Int64Array>(&result, "false_negatives");
    for (k, table) in tables.iter().enumerate() {
        assert_eq!(tp.value(k) as f64, table.point().true_positives);
        assert_eq!(fneg.value(k) as f64, table.point().false_negatives);
        assert_eq!(
            list(&result, "sensitivity_draws", k),
            table.draws(Classification::sensitivity)
        );
    }
    // A group slice holds only the rows of the group, and everyone in it is
    // a case, so kappa and specificity are undefined.
    let kappa = column::<Float64Array>(&result, "kappa");
    let specificity = column::<Float64Array>(&result, "specificity");
    assert!(kappa.is_null(2) && specificity.is_null(2));
    let cases_in_a = (0..40).filter(|i| i % 3 == 0 && i % 5 >= 2).count();
    assert_eq!(
        usize::try_from(tp.value(2) + fneg.value(2)).unwrap(),
        cases_in_a
    );
}

#[test]
fn the_outcome_gap_reads_the_cases_with_an_observed_outcome() {
    let batch = frame();
    let result = call("outcome_gap", &batch, PARAMS).unwrap();
    let names: Vec<&str> = column::<StringArray>(&result, "classification")
        .iter()
        .flatten()
        .collect();
    assert_eq!(names, ["short", "long"]);
    let reference = bools(&batch, "reference");
    let short = bools(&batch, "short");
    let observed: Vec<bool> = (0..40).map(|i| i % 7 != 0).collect();
    let value: Vec<f64> = (0..40).map(|i| f64::from(u8::from(i % 2 == 1))).collect();
    let group: Vec<Option<bool>> = (0..40)
        .map(|i| (reference[i] && observed[i]).then_some(!short[i]))
        .collect();
    let family: Vec<u32> = (0..40).map(|i| i / 2).collect();
    let gap = cluster_mean_difference(
        &family,
        &value,
        &group,
        Bootstrap::new(40, Seed(slice_seed(3, "check:short", 0))),
    )
    .unwrap();
    let estimate = column::<Float64Array>(&result, "estimate");
    assert_eq!(Some(estimate.value(0)), gap.difference.point());
    assert_eq!(
        list(&result, "draws", 0),
        gap.difference.defined().collect::<Vec<_>>()
    );
    let missed = column::<Int64Array>(&result, "n_missed");
    assert_eq!(usize::try_from(missed.value(0)).unwrap(), gap.n[0]);
}

#[test]
fn a_null_outside_the_group_and_outcome_columns_is_refused() {
    let batch = frame();
    let schema = batch.schema();
    let mut columns: Vec<(&str, ArrayRef)> = schema
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .zip(batch.columns().iter().cloned())
        .collect();
    columns[1].1 = Arc::new(BooleanArray::from(vec![None; 40]));
    let broken = RecordBatch::try_from_iter(columns).unwrap();
    let error = call("concordance", &broken, PARAMS).unwrap_err();
    assert_eq!(error.kind, Kind::Input);
    assert!(
        error.message.contains("column short has a null"),
        "{}",
        error.message
    );
    let error = call("outcome_gap", &batch, &format!("{PARAMS}by = \"group\"\n")).unwrap_err();
    assert!(
        error.message.starts_with("parameter by"),
        "{}",
        error.message
    );
}

#[test]
fn a_classification_is_adequate_where_it_meets_both_thresholds() {
    let batch = frame();
    let plain = call("concordance", &batch, &format!("{PARAMS}by = \"group\"\n")).unwrap();
    assert!(plain.column_by_name("adequate").is_none());
    let params = format!("{PARAMS}by = \"group\"\nmin_sensitivity = 0.7\nmin_kappa = 0.5\n");
    let result = call("concordance", &batch, &params).unwrap();
    let sensitivity = column::<Float64Array>(&result, "sensitivity");
    let kappa = column::<Float64Array>(&result, "kappa");
    let adequate = column::<BooleanArray>(&result, "adequate");
    for row in 0..result.num_rows() {
        let expected = !sensitivity.is_null(row)
            && !kappa.is_null(row)
            && sensitivity.value(row) >= 0.7
            && kappa.value(row) >= 0.5;
        assert_eq!(adequate.value(row), expected, "row {row}");
    }
    // The long look-back is adequate overall and the short one is not; in a
    // group of cases only, kappa is undefined and nothing is adequate.
    assert!(adequate.value(1) && !adequate.value(0));
    assert!(!adequate.value(2) && !adequate.value(3));
    let error = call("concordance", &batch, &format!("{PARAMS}min_kappa = 1.5\n")).unwrap_err();
    assert!(
        error.message.starts_with("parameter min_kappa"),
        "{}",
        error.message
    );
    let error = call("outcome_gap", &batch, &format!("{PARAMS}min_kappa = 0.5\n")).unwrap_err();
    assert!(error.message.contains("min_kappa"), "{}", error.message);
}
