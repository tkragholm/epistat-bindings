//! The difference of two groups' weighted means with whole clusters resampled.
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "the test frames have a few hundred rows"
)]

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type};
use arrow_array::{ArrayRef, BooleanArray, Float64Array, RecordBatch, StringArray, UInt32Array};
use epistat_bindings::seed::slice_seed;
use epistat_bindings::{Kind, estimate};
use epistat_core::Seed;
use epistat_rng::{replicate_seed, resample_counts};

const KIND: &str = "resampled_mean_difference";
const PARAMS: &str = "value = \"y\"\nreplicates = 40\nseed = 5\nlevel = 0.9\ndraws = true\n";

struct Person {
    y: Option<f64>,
    weight: f64,
    exposed: bool,
    family: u32,
}

fn people() -> Vec<Person> {
    (0..300_usize)
        .map(|i| Person {
            y: (i % 19 != 0).then(|| (i * 7 % 11) as f64 / 4.0),
            weight: if i % 4 == 0 {
                1.0
            } else {
                0.5 + (i % 5) as f64 / 8.0
            },
            exposed: i % 4 == 0,
            family: (i * 7 % 120) as u32,
        })
        .collect()
}

fn batch(people: &[Person]) -> RecordBatch {
    let columns: Vec<(&str, ArrayRef)> = vec![
        (
            "y",
            Arc::new(people.iter().map(|p| p.y).collect::<Float64Array>()),
        ),
        (
            "weight",
            Arc::new(Float64Array::from_iter_values(
                people.iter().map(|p| p.weight),
            )),
        ),
        (
            "exposed",
            Arc::new(BooleanArray::from(
                people.iter().map(|p| p.exposed).collect::<Vec<_>>(),
            )),
        ),
        (
            "family",
            Arc::new(UInt32Array::from_iter_values(
                people.iter().map(|p| p.family),
            )),
        ),
    ];
    RecordBatch::try_from_iter(columns).unwrap()
}

fn run(batch: &RecordBatch, params: &str) -> RecordBatch {
    estimate(KIND, &[("rows", batch)], params).unwrap()
}

fn doubles(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
    let column = batch.column_by_name(name).unwrap();
    column.as_primitive::<Float64Type>().iter().collect()
}

fn count(batch: &RecordBatch, name: &str) -> Vec<i64> {
    let column = batch.column_by_name(name).unwrap();
    column.as_primitive::<Int64Type>().values().to_vec()
}

fn draws(batch: &RecordBatch) -> Vec<Option<f64>> {
    let lists = batch.column_by_name("draws").unwrap().as_list::<i32>();
    lists
        .value(0)
        .as_primitive::<Float64Type>()
        .iter()
        .collect()
}

/// Each group's weighted mean with every row counted `times` its family.
fn means(people: &[Person], times: impl Fn(u32) -> f64) -> [f64; 2] {
    [true, false].map(|group| {
        let (mut total, mut weight) = (0.0, 0.0);
        for p in people.iter().filter(|p| p.exposed == group) {
            if let Some(y) = p.y {
                total += times(p.family) * p.weight * y;
                weight += times(p.family) * p.weight;
            }
        }
        total / weight
    })
}

fn near(a: f64, b: f64) {
    // A few hundred terms of order one, each sum rounded at every step.
    assert!((a - b).abs() < 1e-12, "{a} against {b}");
}

#[test]
fn the_means_and_draws_are_those_of_resampled_families() {
    let people = people();
    let result = run(&batch(&people), PARAMS);
    let [exposed, comparator] = means(&people, |_| 1.0);
    let estimates = doubles(&result, "estimate");
    near(estimates[0].unwrap(), exposed - comparator);
    near(estimates[1].unwrap(), exposed);
    near(estimates[2].unwrap(), comparator);
    let found = draws(&result);
    assert_eq!(found.len(), 40);
    for (r, draw) in found.iter().enumerate() {
        let times = resample_counts(120, replicate_seed(Seed(5), r as u64));
        let [e, c] = means(&people, |family| f64::from(times[family as usize]));
        near(draw.unwrap(), e - c);
    }
    let (lower, upper) = (doubles(&result, "lower"), doubles(&result, "upper"));
    assert!(lower[0].unwrap() < estimates[0].unwrap() && estimates[0].unwrap() < upper[0].unwrap());
    assert_eq!((lower[1], upper[2]), (None, None));
}

#[test]
fn the_counts_are_of_the_observed_rows_and_their_families() {
    let people = people();
    let result = run(&batch(&people), PARAMS);
    let observed = |group: bool| {
        people
            .iter()
            .filter(move |p| p.exposed == group && p.y.is_some())
    };
    let families = |group: bool| observed(group).map(|p| p.family).collect::<HashSet<_>>();
    for (name, expected) in [
        ("n_exposed", observed(true).count()),
        ("n_comparator", observed(false).count()),
        ("clusters_exposed", families(true).len()),
        ("clusters_comparator", families(false).len()),
        ("replicates", 40),
    ] {
        assert_eq!(count(&result, name), vec![expected as i64; 3], "{name}");
    }
}

#[test]
fn a_slice_names_the_seed_and_the_row_order_does_not_matter() {
    let mut people = people();
    let seed = slice_seed(5, "check", 0);
    let named = run(&batch(&people), &format!("{PARAMS}slice = \"check\"\n"));
    let seeded = PARAMS.replace("seed = 5", &format!("seed = {seed}"));
    assert_eq!(named, run(&batch(&people), &seeded));
    people.reverse();
    assert_eq!(named, run(&batch(&people), &seeded));
}

#[test]
fn a_group_without_rows_has_no_estimate() {
    let mut people = people();
    people.retain(|p| !p.exposed);
    let result = run(&batch(&people), PARAMS);
    let estimates = doubles(&result, "estimate");
    assert_eq!((estimates[0], estimates[1]), (None, None));
    assert!(estimates[2].is_some());
    assert_eq!(count(&result, "replicates")[0], 0);
    assert_eq!(doubles(&result, "lower")[0], None);
}

#[test]
fn labels_weights_and_parameters_out_of_their_domain() {
    let people = people();
    let good = batch(&people);
    let with = |name: &str, column: ArrayRef| {
        let schema = good.schema();
        let columns = schema.fields().iter().map(|f| {
            let own = good.column_by_name(f.name()).unwrap().clone();
            (
                f.name().clone(),
                if f.name() == name {
                    column.clone()
                } else {
                    own
                },
            )
        });
        RecordBatch::try_from_iter(columns.collect::<Vec<_>>()).unwrap()
    };
    // Labels are numbered as they first appear, codes as given.
    let labels: Vec<String> = people.iter().map(|p| format!("f{}", p.family)).collect();
    let labelled = run(&with("family", Arc::new(StringArray::from(labels))), PARAMS);
    assert_eq!(
        doubles(&labelled, "estimate"),
        doubles(&run(&good, PARAMS), "estimate")
    );
    let mut weights: Vec<f64> = people.iter().map(|p| p.weight).collect();
    weights[3] = -1.0;
    let bad = with("weight", Arc::new(Float64Array::from(weights)));
    let error = estimate(KIND, &[("rows", &bad)], PARAMS).unwrap_err();
    assert_eq!(error.kind, Kind::Input);
    assert!(error.message.contains("weight"), "{}", error.message);
    let error = estimate(
        KIND,
        &[("rows", &good)],
        &PARAMS.replace("level = 0.9", "level = 1.5"),
    )
    .unwrap_err();
    assert!(error.message.contains("level"), "{}", error.message);
}
