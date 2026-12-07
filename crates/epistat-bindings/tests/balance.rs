//! Standardised mean differences and variance ratios between two arms.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type};
use arrow_array::{Array, ArrayRef, BooleanArray, Float64Array, RecordBatch, StringArray};
use epistat_bindings::{Kind, estimate, plan, spec};

const EXAMPLE: &str = include_str!("data/example.toml");

/// Three exposed and four comparators before, two of each after.
fn people() -> RecordBatch {
    let exposed = [
        true, true, true, false, false, false, false, true, true, false, false,
    ];
    let columns: Vec<(&str, ArrayRef)> = vec![
        (
            "exposed",
            Arc::new(BooleanArray::from(exposed.map(Some).to_vec())),
        ),
        (
            "stage",
            Arc::new(StringArray::from_iter_values(
                (0..11).map(|i| if i < 7 { "before" } else { "after" }),
            )),
        ),
        (
            "x",
            Arc::new(Float64Array::from(vec![
                Some(1.0),
                Some(2.0),
                Some(6.0),
                Some(0.0),
                Some(2.0),
                Some(4.0),
                None,
                Some(1.0),
                Some(2.0),
                Some(0.0),
                Some(4.0),
            ])),
        ),
        (
            "region",
            Arc::new(StringArray::from(vec![
                Some("east"),
                Some("west"),
                None,
                Some("east"),
                Some("east"),
                Some("west"),
                Some("west"),
                Some("east"),
                Some("west"),
                Some("east"),
                Some("west"),
            ])),
        ),
        (
            "w",
            Arc::new(Float64Array::from(vec![
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 1.5,
            ])),
        ),
    ];
    RecordBatch::try_from_iter(columns).unwrap()
}

const PARAMS: &str = "values = [\"x\"]\ncategories = [\"region\"]\nsample = \"stage\"\n\
    reference = \"before\"\nweight = \"w\"\n";

fn run(params: &str) -> RecordBatch {
    estimate("balance", &[("rows", &people())], params).unwrap()
}

fn texts(batch: &RecordBatch, name: &str) -> Vec<Option<String>> {
    let column = batch.column_by_name(name).unwrap().as_string::<i32>();
    column.iter().map(|v| v.map(str::to_owned)).collect()
}

fn doubles(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
    let column = batch.column_by_name(name).unwrap();
    column.as_primitive::<Float64Type>().iter().collect()
}

fn counts(batch: &RecordBatch, name: &str) -> Vec<Option<i64>> {
    let column = batch.column_by_name(name).unwrap();
    column.as_primitive::<Int64Type>().iter().collect()
}

fn near(found: Option<f64>, expected: f64) {
    let found = found.unwrap();
    assert!((found - expected).abs() < 1e-14, "{found} {expected}");
}

#[test]
fn the_reference_scales_every_sample() {
    let result = run(PARAMS);
    let some = |v: &str| Some(v.to_owned());
    assert_eq!(
        texts(&result, "sample"),
        ["after", "after", "after", "before", "before", "before"].map(some)
    );
    assert_eq!(
        texts(&result, "level"),
        [
            None,
            some("east"),
            some("west"),
            None,
            some("east"),
            some("west")
        ]
    );
    // var(c(1, 2, 6)) is 7 and var(c(0, 2, 4)) is 4.
    let sd = 5.5_f64.sqrt();
    for row in [0, 3] {
        near(doubles(&result, "sd")[row], sd);
    }
    // After: 1.5 against (0.5 * 0 + 1.5 * 4) / 2 = 3.
    near(doubles(&result, "smd")[0], -1.5 / sd);
    near(doubles(&result, "smd")[3], 1.0 / sd);
    near(doubles(&result, "variance_ratio")[3], 7.0 / 4.0);
    // The reliability-weighted variance: 2 - (0.25 + 2.25) / 2 = 0.75 divides
    // 0.5 * 9 + 1.5 * 1 = 6.
    near(doubles(&result, "comparator_variance")[0], 8.0);
    near(doubles(&result, "variance_ratio")[0], 0.5 / 8.0);

    assert_eq!(counts(&result, "people_comparator")[3], Some(4));
    assert_eq!(counts(&result, "n_comparator")[3], Some(3));
    assert_eq!(counts(&result, "levels")[1], Some(2));
    // East is one of two exposed and half the comparators before.
    near(doubles(&result, "exposed_mean")[4], 0.5);
    near(doubles(&result, "comparator_mean")[4], 0.5);
    near(doubles(&result, "comparator_mean")[1], 0.25);
}

#[test]
fn one_sample_scales_itself() {
    let result = run("values = [\"x\"]\n");
    assert_eq!(result.num_rows(), 1);
    assert_eq!(texts(&result, "sample"), [None]);
    // The exposed are 1, 2, 6, 1, 2 and the comparators 0, 2, 4, 0, 4.
    let (v_e, v_c) = (4.3, 4.0);
    near(
        doubles(&result, "smd")[0],
        (2.4 - 2.0) / f64::midpoint(v_e, v_c).sqrt(),
    );
}

#[test]
fn a_null_can_be_a_level_and_many_levels_are_not_split() {
    let params = "categories = [\"region\"]\nnull_level = \"unknown\"\n";
    let result = run(params);
    assert_eq!(result.num_rows(), 3);
    assert_eq!(counts(&result, "n_exposed"), [Some(5); 3]);
    near(doubles(&result, "exposed_mean")[2], 0.2);

    let result = run(&format!("{params}max_levels = 2\n"));
    assert_eq!(result.num_rows(), 1);
    assert_eq!(counts(&result, "levels"), [Some(3)]);
    assert_eq!(counts(&result, "people_exposed"), [Some(5)]);
    assert_eq!(counts(&result, "n_exposed"), [None]);
    assert!(result.column_by_name("level").unwrap().is_null(0));
    assert_eq!(doubles(&result, "smd"), [None]);
}

#[test]
fn a_covariate_that_does_not_vary_has_no_difference() {
    let constant: ArrayRef = Arc::new(Float64Array::from(vec![2.0; 4]));
    let exposed: ArrayRef = Arc::new(BooleanArray::from(vec![true, true, false, false]));
    let batch = RecordBatch::try_from_iter([("exposed", exposed), ("x", constant)]).unwrap();
    let result = estimate("balance", &[("rows", &batch)], "values = [\"x\"]\n").unwrap();
    assert_eq!(doubles(&result, "exposed_mean"), [Some(2.0)]);
    assert_eq!(doubles(&result, "sd"), [Some(0.0)]);
    assert_eq!(doubles(&result, "smd"), [None]);
    assert_eq!(doubles(&result, "variance_ratio"), [None]);
}

#[test]
fn what_cannot_be_compared_is_refused() {
    for (params, message) in [
        ("", "name at least one covariate"),
        ("values = [\"x\", \"x\"]", "x is named twice"),
        (
            "values = [\"x\"]\nsample = \"stage\"",
            "give both or neither",
        ),
        (
            "values = [\"x\"]\nsample = \"stage\"\nreference = \"never\"",
            "no sample \"never\"",
        ),
        (
            "values = [\"x\"]\nweight = \"x\"",
            "column x has a null in row 6",
        ),
    ] {
        let error = estimate("balance", &[("rows", &people())], params).unwrap_err();
        assert_eq!(error.kind, Kind::Input);
        assert!(error.message.contains(message), "{}", error.message);
    }
}

#[test]
fn a_section_plans_the_columns_its_parameters_name() {
    let text = EXAMPLE.replace("version = \"0.5\"", "version = \"0.8\"")
        + "\n[estimands.matching]\nkind = \"balance\"\nvalues = [\"x\"]\n\
           categories = [\"region\"]\nsample = \"stage\"\nreference = \"before\"\n";
    let calls = plan(&spec::read(&text).unwrap(), None).unwrap();
    let call = calls.iter().find(|c| c.estimand == "matching").unwrap();
    assert_eq!(call.columns, ["exposed", "x", "region", "stage"]);

    let older = text.replace("version = \"0.8\"", "version = \"0.7\"");
    let error = spec::read(&older).unwrap_err();
    assert!(error.to_string().contains("0.8"), "{error}");
}
