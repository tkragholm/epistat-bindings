//! Risk differences corrected for missed exposure: against epistat's functions
//! and closed forms, and what is undefined or refused.

use std::sync::Arc;

use arrow_array::builder::{Float64Builder, ListBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type};
use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch};
use epistat_bindings::{Kind, estimate, plan, spec};
use epistat_core::{Bootstrap, Estimate, Probability, Seed};
use epistat_epi::bias::{
    ExposureRecord, ProbOptions, missed_exposure, probabilistic_missed_exposure,
};

const EXAMPLE: &str = include_str!("data/example.toml");
const PARAMS: &str = "replicates = 400\nseed = 7\nkeep = [\"age\"]\n";

/// One row: the difference with its limits, the prevalence, the sensitivity
/// and the sample of it.
#[derive(Clone)]
struct Row {
    estimate: Option<f64>,
    limits: Option<(f64, f64)>,
    prevalence: Option<f64>,
    sensitivity: Option<f64>,
    sample: Option<Vec<Option<f64>>>,
}

fn row() -> Row {
    Row {
        estimate: Some(-0.1),
        limits: Some((-0.14, -0.05)),
        prevalence: Some(0.3),
        sensitivity: Some(0.8),
        sample: Some([0.7, 0.75, 0.85, 0.9].map(Some).to_vec()),
    }
}

/// The frame of `rows`, with the column `sensitivity` when asked for.
fn frame(rows: &[Row], sensitivity: bool) -> RecordBatch {
    let doubles = |value: fn(&Row) -> Option<f64>| -> ArrayRef {
        Arc::new(rows.iter().map(value).collect::<Float64Array>())
    };
    let mut samples = ListBuilder::new(Float64Builder::new());
    for row in rows {
        for &value in row.sample.iter().flatten() {
            samples.values().append_option(value);
        }
        samples.append(row.sample.is_some());
    }
    let ages = Int64Array::from_iter_values((0..rows.len()).map(|i| i64::try_from(i).unwrap()));
    let mut columns: Vec<(&str, ArrayRef)> = vec![
        ("age", Arc::new(ages)),
        ("estimate", doubles(|r| r.estimate)),
        ("lower", doubles(|r| r.limits.map(|l| l.0))),
        ("upper", doubles(|r| r.limits.map(|l| l.1))),
        ("prevalence", doubles(|r| r.prevalence)),
        ("sensitivities", Arc::new(samples.finish())),
    ];
    if sensitivity {
        columns.push(("sensitivity", doubles(|r| r.sensitivity)));
    }
    RecordBatch::try_from_iter_with_nullable(columns.into_iter().map(|(n, a)| (n, a, true)))
        .unwrap()
}

fn corrected(rows: &[Row], sensitivity: bool) -> RecordBatch {
    estimate(
        "missed_exposure",
        &[("rows", &frame(rows, sensitivity))],
        PARAMS,
    )
    .unwrap()
}

fn double(batch: &RecordBatch, name: &str, row: usize) -> Option<f64> {
    let column = batch.column_by_name(name).unwrap();
    column
        .as_primitive::<Float64Type>()
        .iter()
        .nth(row)
        .unwrap()
}

fn counts(batch: &RecordBatch, row: usize) -> (i64, i64) {
    let of = |name: &str| {
        let column = batch.column_by_name(name).unwrap();
        column.as_primitive::<Int64Type>().value(row)
    };
    (of("replicates"), of("discarded"))
}

/// The normal quantile at 0.975.
const Z: f64 = 1.959_963_984_540_054;

#[test]
fn a_row_is_epistats_correction_at_its_sensitivity_and_over_its_sample() {
    let wide = Row {
        prevalence: Some(0.1),
        limits: Some((-0.3, 0.1)),
        ..row()
    };
    let result = corrected(&[row(), wide.clone()], true);
    for (i, row) in [row(), wide].iter().enumerate() {
        let (observed, p) = (row.estimate.unwrap(), row.prevalence.unwrap());
        let (lower, upper) = row.limits.unwrap();
        let point = missed_exposure(ExposureRecord {
            prevalence: Probability::new(p).unwrap(),
            sensitivity: Probability::new(0.8).unwrap(),
        })
        .unwrap();
        assert_eq!(double(&result, "sensitivity", i), Some(0.8));
        assert_eq!(double(&result, "implied_prevalence", i), Some(p / 0.8));
        assert_eq!(double(&result, "inflation", i), point.inflation);
        assert_eq!(double(&result, "corrected", i), point.correct(observed));
        let sample: Vec<f64> = row.sample.iter().flatten().copied().flatten().collect();
        let opts = ProbOptions::new(Bootstrap::new(400, Seed(7))).random_error(true);
        let se = (upper - lower) / (2.0 * Z);
        let drawn = probabilistic_missed_exposure(
            &Estimate::point(observed).with_se(Some(se)),
            Probability::new(p).unwrap(),
            &sample,
            &opts,
        )
        .unwrap();
        let total = drawn.simulated.adjusted_total().unwrap();
        for (name, expected) in [
            ("corrected_lower", total.lower().unwrap()),
            ("corrected_upper", total.upper().unwrap()),
        ] {
            let got = double(&result, name, i).unwrap();
            assert!((got - expected).abs() <= 1e-14, "{name} {got} {expected}");
        }
        assert_eq!(counts(&result, i), (400, 0));
    }
    let names: Vec<String> = result
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    assert_eq!(names[..4], ["age", "estimate", "lower", "upper"]);
}

#[test]
fn an_interval_of_no_width_and_one_sensitivity_give_the_point() {
    let exact = Row {
        limits: Some((-0.1, -0.1)),
        sample: Some(vec![Some(0.8)]),
        ..row()
    };
    let result = corrected(&[exact], true);
    let point = double(&result, "corrected", 0);
    assert_eq!(point, Some(-0.1 * ((1.0 - 0.3) / (1.0 - 0.3 / 0.8))));
    assert_eq!(double(&result, "corrected_lower", 0), point);
    assert_eq!(double(&result, "corrected_upper", 0), point);
}

#[test]
fn without_the_column_the_sensitivity_is_the_median_of_the_sample() {
    // A null in the sample is a replicate without a sensitivity.
    let mut with_null = row();
    with_null.sample.as_mut().unwrap().push(None);
    let result = corrected(&[with_null], false);
    assert_eq!(double(&result, "sensitivity", 0), Some(0.8));
    let given = corrected(&[row()], true);
    for name in ["corrected", "corrected_lower", "corrected_upper"] {
        assert_eq!(double(&result, name, 0), double(&given, name, 0), "{name}");
    }
}

#[test]
fn a_sensitivity_at_or_below_the_prevalence_gives_null_and_is_counted() {
    let some = Row {
        prevalence: Some(0.75),
        ..row()
    };
    let none = Row {
        prevalence: Some(0.9),
        ..row()
    };
    let result = corrected(&[some, none], true);
    // At a prevalence of 0.75 the sensitivity of 0.8 and half of the sample
    // can be corrected for, and 0.75 itself cannot.
    assert!(double(&result, "corrected", 0).is_some());
    let (kept, discarded) = counts(&result, 0);
    assert_eq!(kept + discarded, 400);
    assert!((150..250).contains(&kept), "{kept}");
    assert!(double(&result, "corrected_lower", 0).is_some());
    assert_eq!(double(&result, "implied_prevalence", 1), Some(0.9 / 0.8));
    for name in [
        "inflation",
        "corrected",
        "corrected_lower",
        "corrected_upper",
    ] {
        assert_eq!(double(&result, name, 1), None, "{name}");
    }
    assert_eq!(counts(&result, 1), (0, 400));
}

#[test]
fn what_is_undefined_is_null_and_draws_nothing() {
    let rows = [
        Row {
            estimate: None,
            ..row()
        },
        Row {
            limits: None,
            ..row()
        },
        Row {
            prevalence: None,
            ..row()
        },
        Row {
            sensitivity: None,
            ..row()
        },
        Row {
            sample: None,
            ..row()
        },
        Row {
            sample: Some(Vec::new()),
            ..row()
        },
    ];
    let result = corrected(&rows, true);
    let defined = |name: &str| -> Vec<bool> {
        (0..rows.len())
            .map(|i| double(&result, name, i).is_some())
            .collect()
    };
    assert_eq!(defined("inflation"), [true, true, false, false, true, true]);
    assert_eq!(
        defined("corrected"),
        [false, true, false, false, true, true]
    );
    let limits = [false, false, false, true, false, false];
    assert_eq!(defined("corrected_lower"), limits);
    assert_eq!(defined("corrected_upper"), limits);
    for (i, drawn) in limits.into_iter().enumerate() {
        assert_eq!(counts(&result, i), (if drawn { 400 } else { 0 }, 0), "{i}");
    }
}

#[test]
fn limits_need_three_draws() {
    let batch = frame(&[row()], true);
    for (replicates, defined) in [(2, false), (3, true)] {
        let params = format!("replicates = {replicates}\nseed = 1\n");
        let result = estimate("missed_exposure", &[("rows", &batch)], &params).unwrap();
        assert_eq!(double(&result, "corrected_lower", 0).is_some(), defined);
        assert_eq!(counts(&result, 0), (replicates, 0));
    }
}

#[test]
fn values_out_of_range_and_bad_parameters_are_refused() {
    for (bad, message) in [
        (
            Row {
                prevalence: Some(1.0),
                ..row()
            },
            "column prevalence: 1 in row 1",
        ),
        (
            Row {
                sensitivity: Some(0.0),
                ..row()
            },
            "column sensitivity: 0 in row 1",
        ),
        (
            Row {
                sample: Some(vec![Some(0.8), Some(1.2)]),
                ..row()
            },
            "column sensitivities: 1.2 in row 1",
        ),
        (
            Row {
                limits: Some((0.1, -0.1)),
                ..row()
            },
            "lower limit in row 1",
        ),
    ] {
        let batch = frame(&[row(), bad], true);
        let error = estimate("missed_exposure", &[("rows", &batch)], PARAMS).unwrap_err();
        assert_eq!(error.kind, Kind::Input);
        assert!(error.message.contains(message), "{}", error.message);
    }
    let batch = frame(&[row()], true);
    for (params, message) in [
        ("replicates = 0\nseed = 1", "parameter replicates"),
        ("replicates = 9\nseed = 1\nlevel = 95", "parameter level"),
        (
            "replicates = 9\nseed = 1\nkeep = [\"lower\"]",
            "parameter keep",
        ),
    ] {
        let error = estimate("missed_exposure", &[("rows", &batch)], params).unwrap_err();
        assert!(error.message.contains(message), "{}", error.message);
    }
}

#[test]
fn a_specification_corrects_each_difference_from_version_0_10() {
    let section = "\n[estimands.corrected]\nkind = \"missed_exposure\"\n\
        of = \"main_risk\"\nscales = [\"difference\"]\nreplicates = 2000\n\
        keep = [\"age\"]\n";
    let text = EXAMPLE.replace("version = \"0.5\"", "version = \"0.10\"") + section;
    let read = spec::read(&text).unwrap();
    assert_eq!((read.version.major, read.version.minor), (0, Some(10)));
    let calls = plan(&read, None).unwrap();
    let mine: Vec<_> = calls.iter().filter(|c| c.estimand == "corrected").collect();
    assert_ne!(mine.len(), 0);
    for call in mine {
        assert!(call.reads.is_some());
        let params = call.params.as_ref().unwrap();
        assert_eq!(params["replicates"].as_integer(), Some(2000));
        assert!(params.contains_key("seed"));
    }
    // The minor version is a number, so 0.9 is the earlier one.
    let older = text.replace("version = \"0.10\"", "version = \"0.9\"");
    let error = spec::read(&older).unwrap_err();
    assert!(error.to_string().contains("version 0.10"), "{error}");
}
