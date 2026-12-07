//! Hazard ratios of two arms against values worked out by hand.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, RecordBatch, StringArray,
};
use epistat_bindings::{Kind, estimate, plan, spec};

const EXAMPLE: &str = include_str!("data/example.toml");

/// A person: exit, cause, arm, family and weight.
type Person = (f64, i32, bool, &'static str, f64);

fn frame(people: &[Person]) -> RecordBatch {
    RecordBatch::try_from_iter([
        (
            "time",
            Arc::new(people.iter().map(|p| Some(p.0)).collect::<Float64Array>()) as ArrayRef,
        ),
        (
            "event",
            Arc::new(people.iter().map(|p| Some(p.1)).collect::<Int32Array>()) as _,
        ),
        (
            "exposed",
            Arc::new(people.iter().map(|p| Some(p.2)).collect::<BooleanArray>()) as _,
        ),
        (
            "family",
            Arc::new(people.iter().map(|p| Some(p.3)).collect::<StringArray>()) as _,
        ),
        (
            "weight",
            Arc::new(people.iter().map(|p| Some(p.4)).collect::<Float64Array>()) as _,
        ),
    ])
    .unwrap()
}

fn without_family(batch: &RecordBatch) -> RecordBatch {
    let mut batch = batch.clone();
    batch.remove_column(batch.schema().index_of("family").unwrap());
    batch
}

fn double(batch: &RecordBatch, name: &str, row: usize) -> Option<f64> {
    let column = batch.column_by_name(name).unwrap();
    let column = column.as_primitive::<Float64Type>();
    column.is_valid(row).then(|| column.value(row))
}

fn count(batch: &RecordBatch, name: &str, row: usize) -> Option<i64> {
    let column = batch.column_by_name(name).unwrap();
    let column = column.as_primitive::<Int64Type>();
    column.is_valid(row).then(|| column.value(row))
}

/// The iteration stops when the log likelihood changes by at most 1e-9 of
/// itself, which leaves these small fits within 1e-8 of the maximum.
fn close(found: Option<f64>, expected: f64) {
    let found = found.expect("a value");
    assert!(
        (found - expected).abs() < 1e-8,
        "{found} against {expected}"
    );
}

/// Everyone who has event 1 has it at 1. One exposed person leaves by cause 2
/// before that, and the rest are censored after it.
fn one_event_time() -> Vec<Person> {
    let mut people = vec![(0.5, 2, true, "a", 1.0)];
    people.extend([(1.0, 1, true, "b", 1.0); 3]);
    people.extend([(2.0, 0, true, "c", 1.0); 2]);
    people.extend([(1.0, 1, false, "d", 1.0); 2]);
    people.extend([(2.0, 0, false, "e", 1.0); 6]);
    people
}

#[test]
fn with_one_event_time_the_ratio_is_that_of_the_shares_at_risk() {
    // With Breslow's ties the score is zero at (3 / n1) / (2 / 8), where the
    // person who left by cause 2 is among the n1 exposed at risk only on the
    // subdistribution hazard.
    let params = "hazards = [\"cause_specific\", \"subdistribution\"]\nties = \"breslow\"";
    let result = estimate(
        "hazard_ratio",
        &[("rows", &frame(&one_event_time()))],
        params,
    )
    .unwrap();
    close(double(&result, "hazard_ratio", 0), 2.4);
    close(double(&result, "hazard_ratio", 1), 2.0);
    close(double(&result, "estimate", 1), 2f64.ln());
    for row in 0..2 {
        // The information is 5 p (1 - p), with p = 3 / 5 the exposed share of
        // the events.
        close(double(&result, "se", row), (1.0 / 1.2f64).sqrt());
        close(double(&result, "n_events", row), 5.0);
        assert_eq!(count(&result, "n", row), Some(14));
        assert_eq!(count(&result, "families", row), Some(5));
        assert!(
            result
                .column_by_name("converged")
                .unwrap()
                .as_boolean()
                .value(row)
        );
    }
}

#[test]
fn a_weight_counts_as_that_many_people() {
    let params = "hazards = [\"cause_specific\", \"subdistribution\"]\nties = \"breslow\"";
    let weighted = [
        (0.5, 2, true, "a", 1.0),
        (1.0, 1, true, "b", 3.0),
        (2.0, 0, true, "c", 2.0),
        (1.0, 1, false, "d", 2.0),
        (2.0, 0, false, "e", 6.0),
        (3.0, 1, false, "f", 0.0),
    ];
    let result = estimate("hazard_ratio", &[("rows", &frame(&weighted))], params).unwrap();
    close(double(&result, "hazard_ratio", 0), 2.4);
    close(double(&result, "hazard_ratio", 1), 2.0);
    close(double(&result, "n_events", 0), 5.0);
    // The row of weight 0 is in the frame and in no risk set.
    assert_eq!(count(&result, "n", 0), Some(6));
}

#[test]
fn within_pairs_the_ratio_is_that_of_who_came_first() {
    // The exposed sibling comes first in three families and the other in one.
    // The family of two unexposed and the one of a single person say nothing.
    let mut people = vec![(1.0, 1, false, "x", 1.0), (2.0, 1, false, "x", 1.0)];
    for (family, exposed_first) in [("a", true), ("b", true), ("c", true), ("d", false)] {
        people.push((1.0, 1, exposed_first, family, 1.0));
        people.push((2.0, 1, !exposed_first, family, 1.0));
    }
    people.push((1.0, 1, true, "y", 1.0));
    let batch = frame(&people);
    let params = "hazards = [\"within_family\"]";
    let result = estimate("hazard_ratio", &[("rows", &batch)], params).unwrap();
    close(double(&result, "hazard_ratio", 0), 3.0);
    // The information is 4 p (1 - p) with p = 3 / 4, and here the squared
    // scores of the families sum to the same.
    close(double(&result, "se", 0), (4.0 / 3.0f64).sqrt());
    close(double(&result, "robust_se", 0), (4.0 / 3.0f64).sqrt());
    assert_eq!(count(&result, "n", 0), Some(8));
    assert_eq!(count(&result, "families", 0), Some(4));

    let error = estimate("hazard_ratio", &[("rows", &without_family(&batch))], params).unwrap_err();
    assert_eq!(error.kind, Kind::Input);
    assert!(error.message.contains("family"), "{}", error.message);
}

#[test]
fn without_families_there_is_no_robust_error() {
    let batch = without_family(&frame(&one_event_time()));
    let params = "hazards = [\"cause_specific\", \"subdistribution\"]";
    let result = estimate("hazard_ratio", &[("rows", &batch)], params).unwrap();
    for row in 0..2 {
        assert!(double(&result, "se", row).is_some());
        assert_eq!(double(&result, "robust_se", row), None);
        assert_eq!(count(&result, "families", row), None);
    }
}

#[test]
fn a_likelihood_without_a_maximum_has_no_ratio() {
    let only_exposed_have_events = [
        (1.0, 1, true, "a", 1.0),
        (2.0, 1, true, "b", 1.0),
        (3.0, 0, false, "a", 1.0),
        (3.0, 0, false, "b", 1.0),
    ];
    let no_events = only_exposed_have_events.map(|p| (p.0, 0, p.2, p.3, p.4));
    let one_arm = only_exposed_have_events.map(|p| (p.0, p.1, true, p.3, p.4));
    let params = "hazards = [\"cause_specific\", \"subdistribution\", \"within_family\"]";
    for (people, undefined) in [
        (only_exposed_have_events, &["hazard_ratio"][..]),
        (no_events, &["estimate", "hazard_ratio", "se", "robust_se"]),
        (one_arm, &["estimate", "hazard_ratio", "se", "robust_se"]),
    ] {
        let result = estimate("hazard_ratio", &[("rows", &frame(&people))], params).unwrap();
        for row in 0..3 {
            for column in undefined {
                assert_eq!(double(&result, column, row), None, "{column} of {people:?}");
            }
            let converged = result.column_by_name("converged").unwrap();
            assert!(!converged.as_boolean().value(row), "{people:?}");
        }
    }
}

#[test]
fn a_hazard_named_twice_or_not_at_all_and_cause_0_are_refused() {
    let batch = frame(&one_event_time());
    for (params, message) in [
        ("hazards = []", "parameter hazards"),
        (
            "hazards = [\"cause_specific\", \"cause_specific\"]",
            "parameter hazards",
        ),
        (
            "hazards = [\"cause_specific\"]\ncause = 0",
            "parameter cause",
        ),
    ] {
        let error = estimate("hazard_ratio", &[("rows", &batch)], params).unwrap_err();
        assert!(error.message.contains(message), "{}", error.message);
    }
}

#[test]
fn a_specification_fits_the_models_to_each_outcome() {
    let section = "\n[estimands.hazards]\nkind = \"hazard_ratio\"\n\
        outcomes = [\"school_completion\"]\nhazards = [\"cause_specific\"]\n";
    let text = EXAMPLE.replace("version = \"0.5\"", "version = \"0.9\"") + section;
    let calls = plan(&spec::read(&text).unwrap(), None).unwrap();
    let call = calls.iter().find(|c| c.estimand == "hazards").unwrap();
    assert_eq!(call.kind, "hazard_ratio");
    assert_eq!(call.outcome.as_deref(), Some("school_completion"));
    let older = text.replace("version = \"0.9\"", "version = \"0.8\"");
    let error = spec::read(&older).unwrap_err();
    assert!(error.to_string().contains("0.9"), "{error}");
}
