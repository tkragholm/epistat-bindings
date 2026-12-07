//! Cumulative incidence curves of two arms with their risk sets.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type};
use arrow_array::{ArrayRef, BooleanArray, Float64Array, Int32Array, RecordBatch};
use epistat_bindings::{Kind, estimate, plan, spec};

const EXAMPLE: &str = include_str!("data/example.toml");

/// Four exposed, who leave at 1, 2, 2 and 3, and three comparators of weight a
/// half, two and one.
fn people(entry: Option<[f64; 7]>) -> RecordBatch {
    let mut columns: Vec<(&str, ArrayRef)> = vec![
        (
            "time",
            Arc::new(Float64Array::from(vec![1.0, 2.0, 2.0, 3.0, 1.0, 2.0, 4.0])),
        ),
        (
            "event",
            Arc::new(Int32Array::from(vec![1, 3, 0, 1, 0, 1, 0])),
        ),
        (
            "weight",
            Arc::new(Float64Array::from(vec![1.0, 1.0, 1.0, 1.0, 0.5, 2.0, 1.0])),
        ),
        (
            "exposed",
            Arc::new(BooleanArray::from(vec![
                true, true, true, true, false, false, false,
            ])),
        ),
    ];
    if let Some(entry) = entry {
        columns.push(("entry", Arc::new(Float64Array::from(entry.to_vec()))));
    }
    RecordBatch::try_from_iter(columns).unwrap()
}

/// Each row as its arm, time, state, estimate, weight at risk, people at risk
/// and weighted events.
type Row = (String, f64, String, f64, f64, i64, f64);

fn rows(batch: &RecordBatch) -> Vec<Row> {
    let text = |name: &str, i: usize| {
        let column = batch.column_by_name(name).unwrap();
        column.as_string::<i32>().value(i).to_owned()
    };
    let double = |name: &str, i: usize| {
        let column = batch.column_by_name(name).unwrap();
        column.as_primitive::<Float64Type>().value(i)
    };
    let people = batch.column_by_name("n_at_risk").unwrap();
    (0..batch.num_rows())
        .map(|i| {
            (
                text("arm", i),
                double("time", i),
                text("state", i),
                double("estimate", i),
                double("at_risk", i),
                people.as_primitive::<Int64Type>().value(i),
                double("events", i),
            )
        })
        .collect()
}

fn close(found: &[Row], expected: &[(&str, f64, &str, f64, f64, i64, f64)]) {
    assert_eq!(found.len(), expected.len(), "{found:#?}");
    for (f, e) in found.iter().zip(expected) {
        assert_eq!((f.0.as_str(), f.2.as_str(), f.5), (e.0, e.2, e.5), "{f:?}");
        for (a, b) in [(f.1, e.1), (f.3, e.3), (f.4, e.4), (f.6, e.6)] {
            assert!((a - b).abs() < 1e-15, "{f:?} against {e:?}");
        }
    }
}

#[test]
fn the_curves_of_an_arm_follow_from_its_risk_sets() {
    let result = estimate("incidence_curves", &[("rows", &people(None))], "").unwrap();
    // Cause 2 does not occur and has no curve. The comparators never leave by
    // cause 3 and have its curve at 0, as it occurs among the exposed.
    close(
        &rows(&result),
        &[
            ("exposed", 1.0, "event_free", 0.75, 4.0, 4, 1.0),
            ("exposed", 1.0, "1", 0.25, 4.0, 4, 1.0),
            ("exposed", 1.0, "3", 0.0, 4.0, 4, 1.0),
            ("exposed", 2.0, "event_free", 0.5, 3.0, 3, 1.0),
            ("exposed", 2.0, "1", 0.25, 3.0, 3, 1.0),
            ("exposed", 2.0, "3", 0.25, 3.0, 3, 1.0),
            ("exposed", 3.0, "event_free", 0.0, 1.0, 1, 1.0),
            ("exposed", 3.0, "1", 0.75, 1.0, 1, 1.0),
            ("exposed", 3.0, "3", 0.25, 1.0, 1, 1.0),
            ("comparator", 1.0, "event_free", 1.0, 3.5, 3, 0.0),
            ("comparator", 1.0, "1", 0.0, 3.5, 3, 0.0),
            ("comparator", 1.0, "3", 0.0, 3.5, 3, 0.0),
            ("comparator", 2.0, "event_free", 1.0 / 3.0, 3.0, 2, 2.0),
            ("comparator", 2.0, "1", 2.0 / 3.0, 3.0, 2, 2.0),
            ("comparator", 2.0, "3", 0.0, 3.0, 2, 2.0),
            ("comparator", 4.0, "event_free", 1.0 / 3.0, 1.0, 1, 0.0),
            ("comparator", 4.0, "1", 2.0 / 3.0, 1.0, 1, 0.0),
            ("comparator", 4.0, "3", 0.0, 1.0, 1, 0.0),
        ],
    );
}

#[test]
fn someone_who_enters_late_is_not_at_risk_before() {
    // The third exposed person enters at 1, when the first leaves, and the
    // fourth at 2, so neither is at risk at their entry.
    let people = people(Some([0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0]));
    let result = estimate("incidence_curves", &[("rows", &people)], "causes = [3]").unwrap();
    let exposed: Vec<Row> = rows(&result)
        .into_iter()
        .filter(|row| row.0 == "exposed")
        .collect();
    close(
        &exposed,
        &[
            ("exposed", 1.0, "event_free", 0.5, 2.0, 2, 1.0),
            ("exposed", 1.0, "3", 0.0, 2.0, 2, 1.0),
            ("exposed", 2.0, "event_free", 0.25, 2.0, 2, 1.0),
            ("exposed", 2.0, "3", 0.25, 2.0, 2, 1.0),
            ("exposed", 3.0, "event_free", 0.0, 1.0, 1, 1.0),
            ("exposed", 3.0, "3", 0.25, 1.0, 1, 1.0),
        ],
    );
}

#[test]
fn an_arm_without_rows_has_no_curve() {
    let exposed = people(None).slice(0, 4);
    let result = estimate("incidence_curves", &[("rows", &exposed)], "").unwrap();
    assert!(rows(&result).iter().all(|row| row.0 == "exposed"));
    let none = people(None).slice(0, 0);
    let result = estimate("incidence_curves", &[("rows", &none)], "").unwrap();
    assert_eq!(result.num_rows(), 0);
}

#[test]
fn a_cause_named_twice_or_zero_and_an_entry_after_the_exit_are_refused() {
    let batch = people(None);
    for causes in ["causes = [0]", "causes = [1, 1]"] {
        let error = estimate("incidence_curves", &[("rows", &batch)], causes).unwrap_err();
        assert!(
            error.message.contains("parameter causes"),
            "{}",
            error.message
        );
    }
    let late = people(Some([0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0]));
    let error = estimate("incidence_curves", &[("rows", &late)], "").unwrap_err();
    assert_eq!(error.kind, Kind::Input);
}

#[test]
fn a_specification_gives_each_outcome_its_curves() {
    let section = "\n[estimands.curves]\nkind = \"incidence_curves\"\n\
        outcomes = [\"school_completion\"]\n";
    let text = EXAMPLE.replace("version = \"0.5\"", "version = \"0.8\"") + section;
    let calls = plan(&spec::read(&text).unwrap(), None).unwrap();
    let call = calls.iter().find(|c| c.estimand == "curves").unwrap();
    assert_eq!(call.kind, "incidence_curves");
    assert_eq!(call.outcome.as_deref(), Some("school_completion"));
    let error = spec::read(&(EXAMPLE.to_owned() + section)).unwrap_err();
    assert!(error.to_string().contains("0.8"), "{error}");
}
