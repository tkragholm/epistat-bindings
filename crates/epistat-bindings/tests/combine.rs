//! Combinations of earlier estimates, replicate by replicate.

use std::sync::Arc;

use arrow_array::builder::{Float64Builder, ListBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type};
use arrow_array::{Array, ArrayRef, Float64Array, RecordBatch, StringArray};
use epistat_bindings::{Kind, estimate};
use epistat_core::Level;
use epistat_inference::bootstrap::Replicated;
use epistat_inference::interval::{Percentile, percentile};

type Row<'a> = (&'a str, Option<f64>, Option<Vec<Option<f64>>>);

fn frame(rows: &[Row<'_>]) -> RecordBatch {
    let mut draws = ListBuilder::new(Float64Builder::new());
    for (_, _, values) in rows {
        match values {
            Some(values) => {
                for &value in values {
                    draws.values().append_option(value);
                }
                draws.append(true);
            }
            None => draws.append(false),
        }
    }
    let columns: Vec<(&str, ArrayRef)> = vec![
        (
            "key",
            Arc::new(StringArray::from(
                rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            )),
        ),
        (
            "estimate",
            Arc::new(Float64Array::from(
                rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            )),
        ),
        ("draws", Arc::new(draws.finish())),
    ];
    RecordBatch::try_from_iter(columns).unwrap()
}

fn draws(values: &[f64]) -> Vec<Option<f64>> {
    values.iter().copied().map(Some).collect()
}

fn run(batch: &RecordBatch, params: &str) -> RecordBatch {
    estimate("combine", &[("estimates", batch)], params).unwrap()
}

fn doubles(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
    batch
        .column_by_name(name)
        .unwrap()
        .as_primitive::<Float64Type>()
        .iter()
        .collect()
}

fn row_draws(batch: &RecordBatch, row: usize) -> Option<Vec<Option<f64>>> {
    let list = batch.column_by_name("draws").unwrap().as_list::<i32>();
    list.is_valid(row).then(|| {
        list.value(row)
            .as_primitive::<Float64Type>()
            .iter()
            .collect()
    })
}

fn sample() -> RecordBatch {
    let a: Vec<f64> = (0..20).map(|r| 0.30 + f64::from(r) * 0.001).collect();
    let b: Vec<f64> = (0..20).map(|r| 0.20 - f64::from(r) * 0.002).collect();
    frame(&[
        ("a", Some(0.3), Some(draws(&a))),
        ("b", Some(0.2), Some(draws(&b))),
        ("zero", Some(0.0), Some(draws(&[0.0; 20]))),
        ("bare", Some(1.5), None),
    ])
}

#[test]
fn each_rule_is_that_of_replicated() {
    let batch = sample();
    let result = run(
        &batch,
        "level = 0.9\ncombinations = [\n\
         { key = \"a\", rule = \"interval\", of = [\"a\"] },\n\
         { key = \"a-b\", rule = \"difference\", of = [\"a\", \"b\"] },\n\
         { key = \"a/b\", rule = \"ratio\", of = [\"a\", \"b\"] },\n\
         { key = \"b of a\", rule = \"share\", of = [\"b\", \"a\"] },\n\
         { key = \"pool\", rule = \"sum\", of = [\"a\", \"b\"], weights = [0.25, 0.75] },\n\
         ]\n",
    );
    assert_eq!(
        result
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect::<Vec<_>>(),
        [
            "key",
            "rule",
            "estimate",
            "lower",
            "upper",
            "replicates",
            "draws"
        ]
    );
    let a = Replicated::new(
        Some(0.3),
        draws(
            &(0..20)
                .map(|r| 0.30 + f64::from(r) * 0.001)
                .collect::<Vec<_>>(),
        ),
    );
    let b = Replicated::new(
        Some(0.2),
        draws(
            &(0..20)
                .map(|r| 0.20 - f64::from(r) * 0.002)
                .collect::<Vec<_>>(),
        ),
    );
    let expected = [
        a.clone(),
        a.difference(&b).unwrap(),
        a.ratio(&b).unwrap(),
        b.share(&a).unwrap(),
        Replicated::weighted_sum(&[(0.25, &a), (0.75, &b)]).unwrap(),
    ];
    let estimates = doubles(&result, "estimate");
    for (row, want) in expected.iter().enumerate() {
        assert_eq!(
            estimates[row].map(f64::to_bits),
            want.point().map(f64::to_bits)
        );
        assert_eq!(row_draws(&result, row).unwrap(), want.draws());
    }
    let replicates = result
        .column_by_name("replicates")
        .unwrap()
        .as_primitive::<Int64Type>();
    assert_eq!(replicates.value(0), 20);
    let (lower, upper) = (doubles(&result, "lower"), doubles(&result, "upper"));
    let mut sorted: Vec<f64> = expected[1].defined().collect();
    let want = percentile(
        &mut sorted,
        Level::confidence(0.9).unwrap(),
        Percentile::Type7,
    )
    .unwrap();
    assert_eq!((lower[1], upper[1]), (want.lower, want.upper));
}

#[test]
fn undefined_values_are_null() {
    let batch = sample();
    let result = run(
        &batch,
        "combinations = [\n\
         { key = \"r\", rule = \"ratio\", of = [\"a\", \"zero\"] },\n\
         { key = \"s\", rule = \"sum\", of = [\"a\", \"bare\"] },\n\
         ]\n",
    );
    assert_eq!(doubles(&result, "estimate"), [None, Some(1.8)]);
    assert_eq!(doubles(&result, "lower"), [None, None]);
    assert_eq!(row_draws(&result, 0).unwrap(), vec![None; 20]);
    assert_eq!(row_draws(&result, 1), None, "a term without draws");
    let nan = frame(&[("n", Some(f64::NAN), Some(draws(&[1.0, f64::NAN, 2.0])))]);
    let result = run(
        &nan,
        "combinations = [{ key = \"n\", rule = \"interval\", of = [\"n\"] }]",
    );
    assert_eq!(doubles(&result, "estimate"), [None]);
    assert_eq!(row_draws(&result, 0).unwrap(), [Some(1.0), None, Some(2.0)]);
}

#[test]
fn what_cannot_be_combined_is_refused() {
    let batch = sample();
    let refused = |batch: &RecordBatch, params: &str| {
        let error = estimate("combine", &[("estimates", batch)], params).unwrap_err();
        assert_eq!(error.kind, Kind::Input);
        error.message
    };
    assert!(
        refused(
            &batch,
            "combinations = [{ key = \"x\", rule = \"difference\", of = [\"a\"] }]"
        )
        .contains("combines 2 estimates")
    );
    assert!(
        refused(
            &batch,
            "combinations = [{ key = \"x\", rule = \"ratio\", of = [\"a\", \"b\"], weights = [1.0, 1.0] }]"
        )
        .contains("only the rule sum takes weights")
    );
    assert!(
        refused(
            &batch,
            "combinations = [{ key = \"x\", rule = \"interval\", of = [\"c\"] }]"
        )
        .contains("no estimate with key \"c\"")
    );
    let short = frame(&[
        ("a", Some(1.0), Some(draws(&[1.0, 2.0]))),
        ("b", Some(1.0), Some(draws(&[1.0]))),
    ]);
    assert!(
        refused(
            &short,
            "combinations = [{ key = \"x\", rule = \"difference\", of = [\"a\", \"b\"] }]"
        )
        .contains("combination x")
    );
    let twice = frame(&[("a", Some(1.0), None), ("a", Some(2.0), None)]);
    assert!(refused(&twice, "combinations = []").contains("names \"a\" twice"));
}
