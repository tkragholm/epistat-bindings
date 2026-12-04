//! The registry: every kind is described and reached through `estimate`,
//! the packages name no kind, and a kind without a section of its own is
//! planned from the keys every section has.

use std::sync::Arc;

use arrow_array::builder::{Float64Builder, ListBuilder};
use arrow_array::{ArrayRef, Float64Array, RecordBatch, StringArray};
use epistat_bindings::estimator::Presence;
use epistat_bindings::{KINDS, Kind, describe, estimate, first_input, plan, spec};

const EXAMPLE: &str = include_str!("data/example.toml");

#[test]
fn every_kind_is_described() {
    for &kind in KINDS {
        let d = describe(kind).unwrap();
        assert_eq!(d.kind, kind);
        assert!(!d.summary.is_empty(), "{kind}");
        assert!(!d.inputs.is_empty(), "{kind}");
        assert_eq!(first_input(kind), Some(d.inputs[0].name), "{kind}");
        assert!(!d.params.is_empty(), "{kind}");
        assert!(
            d.result
                .iter()
                .any(|column| column.presence == Presence::Required),
            "{kind}"
        );
        let json = serde_json::to_value(&d).unwrap();
        assert!(json["schema"]["properties"].is_object(), "{kind}");
    }
    let mut sorted = KINDS.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), KINDS.len(), "a kind is registered twice");
}

#[test]
fn an_unknown_kind_or_frame_is_refused() {
    let batch = estimates(&[("a", Some(1.0), None)]);
    let error = estimate("no_such_kind", &[("rows", &batch)], "").unwrap_err();
    assert_eq!(error.kind, Kind::Unsupported);
    assert!(error.message.contains("combine"), "{}", error.message);
    let error = estimate("combine", &[("rows", &batch)], "combinations = []").unwrap_err();
    assert_eq!(error.kind, Kind::Input);
    assert!(
        error.message.contains("reads no frame named \"rows\""),
        "{}",
        error.message
    );
    let error = estimate("combine", &[], "combinations = []").unwrap_err();
    assert!(
        error.message.contains("needs the frame \"estimates\""),
        "{}",
        error.message
    );
    assert_eq!(
        describe("no_such_kind").unwrap_err().kind,
        Kind::Unsupported
    );
}

/// The packages reach every kind through `estimate`, so neither names one.
#[test]
fn the_packages_name_no_kind() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    for file in ["python/epistat/__init__.py", "r/epistat/R/epistat.R"] {
        let text = std::fs::read_to_string(format!("{root}/{file}")).unwrap();
        for &kind in KINDS {
            let named = text
                .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .any(|word| word == kind);
            assert!(!named, "{file} names the kind {kind}");
        }
    }
}

/// A row of an earlier result: its key, estimate and draws.
type Earlier<'a> = (&'a str, Option<f64>, Option<&'a [Option<f64>]>);

fn estimates(rows: &[Earlier<'_>]) -> RecordBatch {
    let mut draws = ListBuilder::new(Float64Builder::new());
    for (_, _, values) in rows {
        match values {
            Some(values) => {
                for &value in *values {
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

fn spec_with(extra: &str) -> String {
    format!("{EXAMPLE}\n{extra}")
}

#[test]
fn a_kind_without_a_section_of_its_own_is_planned_per_outcome() {
    let text = spec_with(
        "[estimands.ratio_only]\nkind = \"risk_ratio\"\noutcomes = [\"school_completion\"]\n\
         ages = [18.0]\n",
    );
    let calls = plan(&spec::read(&text).unwrap(), None).unwrap();
    let calls: Vec<_> = calls
        .iter()
        .filter(|c| c.estimand == "ratio_only")
        .collect();
    assert_eq!(calls.len(), 1);
    let params = calls[0].params.as_ref().unwrap();
    assert_eq!(calls[0].kind, "risk_ratio");
    assert_eq!(calls[0].outcome.as_deref(), Some("school_completion"));
    assert_eq!(params["replicates"].as_integer(), Some(199));
    assert_eq!(params["level"].as_float(), Some(0.9));
    assert_eq!(
        params["slice"].as_str(),
        Some("ratio_only|school_completion")
    );
    assert!(calls[0].columns.contains(&"time".to_owned()));
}

#[test]
fn a_kind_that_reads_another_estimand_is_one_call_per_call_of_it() {
    let text = spec_with(
        "[estimands.pooled]\nkind = \"combine\"\nof = \"main_risk\"\n\
         combinations = [{ key = \"pool\", rule = \"sum\", of = [\"a\", \"b\"], weights = [0.5, 0.5] }]\n",
    );
    let calls = plan(&spec::read(&text).unwrap(), None).unwrap();
    let read: Vec<_> = calls
        .iter()
        .filter(|c| c.estimand == "main_risk" && c.runs)
        .filter_map(|c| c.params.as_ref()?.get("slice")?.as_str())
        .collect();
    let pooled: Vec<_> = calls.iter().filter(|c| c.estimand == "pooled").collect();
    assert_eq!(pooled.len(), read.len());
    for (call, slice) in pooled.iter().zip(&read) {
        assert_eq!(call.reads.as_deref(), Some(*slice));
        let params = call.params.as_ref().unwrap();
        assert_eq!(params["level"].as_float(), Some(0.9));
        assert!(!params.contains_key("slice"), "combine draws nothing");
    }
}

#[test]
fn a_section_the_kind_refuses_is_a_specification_error() {
    let text = spec_with(
        "[estimands.pooled]\nkind = \"combine\"\nof = \"main_risk\"\n\
         combinations = [{ key = \"pool\", rule = \"ratio\", of = [\"a\"] }]\n",
    );
    let error = plan(&spec::read(&text).unwrap(), None).unwrap_err();
    assert_eq!(error.kind, Kind::Spec);
    assert!(
        error.message.contains("estimands.pooled"),
        "{}",
        error.message
    );
    let text = spec_with("[estimands.pooled]\nkind = \"combine\"\nof = \"nothing\"\n");
    let error = spec::read(&text).unwrap_err();
    assert!(
        error.message.contains("there is no estimand"),
        "{}",
        error.message
    );
}
