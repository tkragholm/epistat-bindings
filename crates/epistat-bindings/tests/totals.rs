//! Totals over people and their shares, and estimates restated as totals.
#![expect(
    clippy::cast_precision_loss,
    reason = "the test frames have a few hundred rows"
)]

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type};
use arrow_array::{ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, UInt32Array};
use epistat_bindings::{Kind, estimate, plan, spec};
use epistat_core::{Bootstrap, Seed};
use epistat_inference::bootstrap::cluster_totals;

const EXAMPLE: &str = include_str!("data/example.toml");
const ROWS: usize = 240;

/// The term of each row: `y` for an exposed person, `-w y` for a comparator.
fn term(i: usize) -> f64 {
    let y = f64::from(u8::from(i % 5 < 2));
    if i.is_multiple_of(3) {
        y
    } else {
        -y * (0.2 + (i % 7) as f64 / 11.0)
    }
}

/// The share of row `i` in the first of two groups of the exposed: whole for
/// the exposed in it, a part for the comparators, none for the other exposed.
fn part(i: usize) -> Option<f64> {
    match (i.is_multiple_of(3), i.is_multiple_of(2)) {
        (true, true) => Some(1.0),
        (true, false) => None,
        (false, _) => Some(0.25),
    }
}

fn people() -> RecordBatch {
    let all = Float64Array::from_iter_values((0..ROWS).map(term));
    let first: Float64Array = (0..ROWS).map(|i| part(i).map(|p| p * term(i))).collect();
    let nothing: Float64Array = (0..ROWS).map(|_| Some(0.0)).collect();
    let exposed: BooleanArray = (0..ROWS).map(|i| Some(i.is_multiple_of(3))).collect();
    let family = UInt32Array::from_iter_values((0..ROWS).map(|i| u32::try_from(i / 2).unwrap()));
    let columns: Vec<(&str, ArrayRef)> = vec![
        ("all", Arc::new(all)),
        ("first", Arc::new(first)),
        ("nothing", Arc::new(nothing)),
        ("exposed", Arc::new(exposed)),
        ("family", Arc::new(family)),
    ];
    RecordBatch::try_from_iter(columns).unwrap()
}

const PARAMS: &str = "values = [\"all\", \"first\", \"nothing\"]\nreplicates = 40\nseed = 9\n\
    draws = true\nshares = [{ key = \"first_of_all\", of = [\"first\", \"all\"] }, \
    { key = \"undefined\", of = [\"all\", \"nothing\"] }]\n";

fn doubles(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
    let column = batch.column_by_name(name).unwrap();
    column.as_primitive::<Float64Type>().iter().collect()
}

fn counts(batch: &RecordBatch, name: &str) -> Vec<Option<i64>> {
    let column = batch.column_by_name(name).unwrap();
    column.as_primitive::<Int64Type>().iter().collect()
}

fn draws(batch: &RecordBatch, row: usize) -> Vec<Option<f64>> {
    let lists = batch.column_by_name("draws").unwrap().as_list::<i32>();
    lists
        .value(row)
        .as_primitive::<Float64Type>()
        .iter()
        .collect()
}

#[test]
fn a_total_and_its_draws_are_those_of_the_family_sums() {
    let result = estimate("totals", &[("rows", &people())], PARAMS).unwrap();
    let families = |column: &dyn Fn(usize) -> f64| -> Vec<f64> {
        (0..ROWS / 2)
            .map(|f| column(2 * f) + column(2 * f + 1))
            .collect()
    };
    let all = families(&term);
    let first = families(&|i| part(i).unwrap_or(0.0) * term(i));
    let drawn = cluster_totals(&[&all, &first], Bootstrap::new(40, Seed(9))).unwrap();
    let close = |a: Option<f64>, b: f64| assert!((a.unwrap() - b).abs() < 1e-12, "{a:?} {b}");
    close(doubles(&result, "estimate")[0], all.iter().sum());
    close(doubles(&result, "estimate")[1], first.iter().sum());
    for (row, pair) in drawn.chunks(2).enumerate() {
        close(draws(&result, 0)[row], pair[0]);
        close(draws(&result, 1)[row], pair[1]);
        close(draws(&result, 3)[row], pair[1] / pair[0]);
    }
    let estimates = doubles(&result, "estimate");
    close(estimates[3], estimates[1].unwrap() / estimates[0].unwrap());
}

#[test]
fn the_counts_are_the_people_of_each_arm_in_the_total() {
    let result = estimate("totals", &[("rows", &people())], PARAMS).unwrap();
    let count = |keep: &dyn Fn(usize) -> bool| {
        Some(i64::try_from((0..ROWS).filter(|&i| keep(i)).count()).unwrap())
    };
    assert_eq!(
        counts(&result, "n_exposed")[1],
        count(&|i| i.is_multiple_of(3) && i.is_multiple_of(2))
    );
    assert_eq!(
        counts(&result, "n_comparator")[1],
        count(&|i| !i.is_multiple_of(3))
    );
    assert_eq!(
        counts(&result, "n_nonzero_exposed")[1],
        count(&|i| i.is_multiple_of(3) && i.is_multiple_of(2) && i % 5 < 2)
    );
    assert_eq!(
        counts(&result, "n_nonzero_comparator")[0],
        count(&|i| !i.is_multiple_of(3) && i % 5 < 2)
    );
    assert_eq!(counts(&result, "n_exposed")[3], None);
}

#[test]
fn a_share_of_nothing_is_undefined() {
    let result = estimate("totals", &[("rows", &people())], PARAMS).unwrap();
    assert_eq!(doubles(&result, "estimate")[4], None);
    assert_eq!(doubles(&result, "lower")[4], None);
    assert_eq!(counts(&result, "replicates")[4], Some(0));
}

#[test]
fn a_slice_names_the_seed_of_the_draws() {
    let draw = |slice: &str| {
        let params = format!("{PARAMS}slice = \"{slice}\"\n");
        draws(
            &estimate("totals", &[("rows", &people())], &params).unwrap(),
            0,
        )
    };
    assert_eq!(draw("a"), draw("a"));
    assert_ne!(draw("a"), draw("b"));
}

#[test]
fn totals_refuse_what_they_cannot_name() {
    for (params, message) in [
        ("values = []", "names no column"),
        ("values = [\"all\", \"all\"]", "all is named twice"),
        (
            "values = [\"all\"]\nshares = [{ key = \"a\", of = [\"all\", \"first\"] }]",
            "\"first\" is not one of values",
        ),
    ] {
        let params = format!("{params}\nreplicates = 0\nseed = 1\n");
        let error = estimate("totals", &[("rows", &people())], &params).unwrap_err();
        assert_eq!(error.kind, Kind::Input);
        assert!(error.message.contains(message), "{}", error.message);
    }
}

fn differences(people: [i64; 2], cohorts: [i64; 2]) -> RecordBatch {
    let double = |values: Vec<Option<f64>>| -> ArrayRef { Arc::new(Float64Array::from(values)) };
    let integer = |values: [i64; 2]| -> ArrayRef { Arc::new(Int64Array::from(values.to_vec())) };
    let columns: Vec<(&str, ArrayRef, bool)> = vec![
        ("age", integer([20, 25]), true),
        ("estimate", double(vec![Some(-0.25), None]), true),
        ("lower", double(vec![Some(-0.5), None]), true),
        ("upper", double(vec![Some(0.125), None]), true),
        ("exposed_people", integer(people), true),
        ("cohorts", integer(cohorts), true),
    ];
    RecordBatch::try_from_iter_with_nullable(columns).unwrap()
}

#[test]
fn a_difference_is_restated_as_people_and_people_per_cohort() {
    let batch = differences([64, 64], [4, 4]);
    let params = "people = \"exposed_people\"\nunits = \"cohorts\"\nkeep = [\"age\"]\n";
    let result = estimate("rescale", &[("rows", &batch)], params).unwrap();
    for (name, value) in [
        ("estimate", -0.25),
        ("people", 64.0),
        ("units", 4.0),
        ("total", -16.0),
        ("total_lower", -32.0),
        ("total_upper", 8.0),
        ("per_unit", -4.0),
        ("per_unit_lower", -8.0),
        ("per_unit_upper", 2.0),
    ] {
        assert_eq!(doubles(&result, name)[0], Some(value), "{name}");
    }
    assert_eq!(doubles(&result, "total")[1], None);
    assert_eq!(counts(&result, "age"), [Some(20), Some(25)]);
    let alone = estimate(
        "rescale",
        &[("rows", &batch)],
        "people = \"exposed_people\"\n",
    )
    .unwrap();
    assert_eq!(doubles(&alone, "total")[0], Some(-16.0));
    assert_eq!(doubles(&alone, "per_unit")[0], None);
    let of_totals = estimate("rescale", &[("rows", &batch)], "units = \"cohorts\"\n").unwrap();
    assert_eq!(doubles(&of_totals, "total")[0], Some(-0.25));
    assert_eq!(doubles(&of_totals, "per_unit_upper")[0], Some(0.03125));
    for (params, message) in [
        ("", "at least one"),
        (
            "units = \"cohorts\"\nkeep = [\"lower\"]",
            "a column of the result itself",
        ),
    ] {
        let error = estimate("rescale", &[("rows", &batch)], params).unwrap_err();
        assert!(error.message.contains(message), "{}", error.message);
    }
}

#[test]
fn a_negative_number_of_people_and_no_cohort_are_refused() {
    let params = "people = \"exposed_people\"\nunits = \"cohorts\"\n";
    for (batch, message) in [
        (differences([64, -1], [4, 4]), "-1 in row 1"),
        (differences([64, 64], [0, 4]), "0 in row 0 is not positive"),
    ] {
        let error = estimate("rescale", &[("rows", &batch)], params).unwrap_err();
        assert_eq!(error.kind, Kind::Input);
        assert!(error.message.contains(message), "{}", error.message);
    }
}

#[test]
fn a_section_reads_the_scales_it_names() {
    let section = |scales: &str| {
        EXAMPLE.replace("version = \"0.5\"", "version = \"0.8\"")
            + "\n[estimands.numbers]\nkind = \"rescale\"\nof = \"main_risk\"\npeople = \"n\"\n"
            + scales
    };
    let kinds = |text: &str| -> Vec<String> {
        let calls = plan(&spec::read(text).unwrap(), None).unwrap();
        let mine = calls.iter().filter(|c| c.estimand == "numbers");
        mine.filter_map(|c| c.reads.clone()).collect()
    };
    let both = kinds(&section(""));
    let differences = kinds(&section("scales = [\"difference\"]\n"));
    let ratios = kinds(&section("scales = [\"ratio\"]\n"));
    assert_eq!(both.len(), differences.len() + ratios.len());
    assert!(!differences.is_empty() && !ratios.is_empty());
    assert!(differences.iter().all(|slice| !ratios.contains(slice)));

    let without = section("scales = [\"ratio\"]\n").replace("of = \"main_risk\"\npeople", "people");
    let error = spec::read(&without).unwrap_err();
    assert!(error.to_string().contains("scales"), "{error}");
}
