//! The risk difference call: its numbers against the estimator run directly,
//! and what it refuses.

use std::sync::Arc;

use arrow_array::types::Int32Type;
use arrow_array::{
    Array, ArrayRef, BooleanArray, DictionaryArray, Float64Array, Int32Array, Int64Array,
    RecordBatch, StringArray, StringViewArray,
};
use epistat_bindings::{Kind, c_data, call};
use epistat_core::CaseWeights;
use epistat_survival::SurvData;
use epistat_survival::aalen_johansen::{AalenJohansenOptions, estimate};

const PARAMS: &str =
    "ages = [2.0, 4.0, 10.0]\ncause = 1\nreplicates = 50\nseed = 1\nlevel = 0.95\n";

fn frame(columns: Vec<(&str, ArrayRef)>) -> RecordBatch {
    RecordBatch::try_from_iter(columns).unwrap()
}

fn base() -> Vec<(&'static str, ArrayRef)> {
    vec![
        (
            "time",
            Arc::new(Float64Array::from(vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2.5, 3.5,
            ])) as ArrayRef,
        ),
        (
            "event",
            Arc::new(Int32Array::from(vec![1, 0, 2, 1, 0, 1, 1, 0])),
        ),
        (
            "weight",
            Arc::new(Float64Array::from(vec![
                1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 1.0, 1.0,
            ])),
        ),
        (
            "exposed",
            Arc::new(BooleanArray::from(vec![
                true, true, true, true, false, false, false, false,
            ])),
        ),
        (
            "family",
            Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4, 5, 6, 6])),
        ),
        (
            "sex",
            Arc::new(StringArray::from(vec![
                "m", "f", "m", "f", "m", "f", "m", "f",
            ])),
        ),
    ]
}

fn floats(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
    let column = batch.column_by_name(name).unwrap();
    let values = column.as_any().downcast_ref::<Float64Array>().unwrap();
    values.iter().collect()
}

fn texts(batch: &RecordBatch, name: &str) -> Vec<String> {
    let column = batch.column_by_name(name).unwrap();
    let values = column.as_any().downcast_ref::<StringArray>().unwrap();
    values.iter().map(|v| v.unwrap().to_owned()).collect()
}

fn refused(batch: &RecordBatch, params: &str) -> String {
    let error = call("risk_difference", batch, params).unwrap_err();
    assert_eq!(error.kind, Kind::Input, "{}", error.message);
    error.message
}

/// The Aalen-Johansen incidence of cause 1 in one arm at `age`, run directly.
fn incidence(time: &[f64], event: &[i32], weight: &[f64], age: f64) -> f64 {
    let data = SurvData::builder(time, event)
        .n_codes(2)
        .case_weights(CaseWeights::new(weight).unwrap())
        .build()
        .unwrap();
    let curves = estimate(&data, None, &AalenJohansenOptions::default()).unwrap();
    let cause = curves.causes.iter().position(|&c| c == 1).unwrap();
    curves
        .time
        .iter()
        .zip(&curves.cif[cause])
        .rfind(|(t, _)| **t <= age)
        .map_or(0.0, |(_, v)| *v)
}

#[test]
fn the_whole_frame_is_the_difference_of_the_arms_incidence() {
    let result = call("risk_difference", &frame(base()), PARAMS).unwrap();
    assert_eq!(result.num_rows(), 3);
    let estimate = floats(&result, "estimate");
    let horizon = floats(&result, "horizon");
    for (i, age) in [2.0, 4.0].into_iter().enumerate() {
        let exposed = incidence(&[1.0, 2.0, 3.0, 4.0], &[1, 0, 2, 1], &[1.0; 4], age);
        let comparator = incidence(
            &[5.0, 6.0, 2.5, 3.5],
            &[0, 1, 1, 0],
            &[0.5, 0.5, 1.0, 1.0],
            age,
        );
        assert_eq!(
            estimate[i].unwrap().to_bits(),
            (exposed - comparator).to_bits()
        );
    }
    // The exposed arm ends in an event and the comparator arm in an event at
    // 6, so both are observed without limit and 10 is within the horizon.
    assert_eq!(horizon[0], Some(f64::INFINITY));
    assert!(estimate[2].is_some());
    for (low, high) in floats(&result, "lower")
        .iter()
        .zip(floats(&result, "upper"))
    {
        assert!(low.unwrap() <= high.unwrap());
    }
}

#[test]
fn cells_follow_the_whole_frame_in_the_order_of_each_axis() {
    let params = format!("{PARAMS}by = [\"sex\"]\n");
    let result = call("risk_difference", &frame(base()), &params).unwrap();
    assert_eq!(result.num_rows(), 9);
    assert_eq!(
        texts(&result, "axis"),
        [
            "overall", "overall", "overall", "sex", "sex", "sex", "sex", "sex", "sex"
        ]
    );
    assert_eq!(texts(&result, "level")[3..], ["f", "f", "f", "m", "m", "m"]);

    // A dictionary keeps its own order, as an R factor does.
    let keys = Int32Array::from(vec![0, 1, 0, 1, 0, 1, 0, 1]);
    let sex = DictionaryArray::<Int32Type>::try_new(
        keys,
        Arc::new(StringArray::from(vec!["m", "f", "x"])),
    )
    .unwrap();
    let mut columns = base();
    columns[5] = ("sex", Arc::new(sex));
    let result = call("risk_difference", &frame(columns), &params).unwrap();
    assert_eq!(texts(&result, "level")[3..], ["m", "m", "m", "f", "f", "f"]);

    // Text as Polars holds it gives the same cells.
    let mut columns = base();
    columns[5] = (
        "sex",
        Arc::new(StringViewArray::from(vec![
            "m", "f", "m", "f", "m", "f", "m", "f",
        ])),
    );
    let view = call("risk_difference", &frame(columns), &params).unwrap();
    let plain = call("risk_difference", &frame(base()), &params).unwrap();
    assert_eq!(view, plain);
}

#[test]
fn a_cell_past_its_horizon_has_no_estimate() {
    let params = format!("{PARAMS}by = [\"sex\"]\n");
    let result = call("risk_difference", &frame(base()), &params).unwrap();
    // The male comparators end with a censoring at 5, so the cell is observed
    // to 5 and its estimate at 10 is undefined, as is its interval.
    let row = 8;
    assert_eq!(texts(&result, "level")[row], "m");
    assert_eq!(floats(&result, "horizon")[row], Some(5.0));
    assert_eq!(floats(&result, "estimate")[row], None);
    assert_eq!(floats(&result, "lower")[row], None);
    assert_eq!(floats(&result, "upper")[row], None);
}

#[test]
fn the_same_seed_gives_the_same_draws_and_another_seed_others() {
    let params = format!("{PARAMS}draws = true\n");
    let a = call("risk_difference", &frame(base()), &params).unwrap();
    let b = call("risk_difference", &frame(base()), &params).unwrap();
    assert_eq!(a, b);
    let c = call(
        "risk_difference",
        &frame(base()),
        &params.replace("seed = 1", "seed = 2"),
    )
    .unwrap();
    assert_ne!(a.column_by_name("draws"), c.column_by_name("draws"));
    assert_eq!(floats(&a, "estimate"), floats(&c, "estimate"));
}

#[test]
fn fewer_than_three_replicates_give_no_interval() {
    let params = PARAMS.replace("replicates = 50", "replicates = 2");
    let result = call("risk_difference", &frame(base()), &params).unwrap();
    assert!(floats(&result, "lower").iter().all(Option::is_none));
    assert!(floats(&result, "estimate").iter().all(Option::is_some));
}

#[test]
fn columns_convert_only_when_every_value_does() {
    let reference = call("risk_difference", &frame(base()), PARAMS).unwrap();
    // R holds whole numbers as doubles, Polars integers as 64 bits.
    let mut columns = base();
    columns[1] = (
        "event",
        Arc::new(Float64Array::from(vec![
            1.0, 0.0, 2.0, 1.0, 0.0, 1.0, 1.0, 0.0,
        ])),
    );
    columns[4] = (
        "family",
        Arc::new(Int64Array::from(vec![0, 1, 2, 3, 4, 5, 6, 6])),
    );
    assert_eq!(
        call("risk_difference", &frame(columns), PARAMS).unwrap(),
        reference
    );

    let mut columns = base();
    columns[1] = (
        "event",
        Arc::new(Float64Array::from(vec![
            1.0, 0.5, 2.0, 1.0, 0.0, 1.0, 1.0, 0.0,
        ])),
    );
    let m = refused(&frame(columns), PARAMS);
    assert!(m.contains("column event holds 0.5 in row 1"), "{m}");
    let mut columns = base();
    columns[4] = (
        "family",
        Arc::new(Int32Array::from(vec![0, 1, 2, 3, -4, 5, 6, 6])),
    );
    let m = refused(&frame(columns), PARAMS);
    assert!(m.contains("column family holds -4 in row 4"), "{m}");
    let mut columns = base();
    columns[3] = (
        "exposed",
        Arc::new(Int32Array::from(vec![1, 1, 1, 1, 0, 0, 0, 0])),
    );
    let m = refused(&frame(columns), PARAMS);
    assert!(
        m.contains("column exposed is Int32, and a Boolean column was expected"),
        "{m}"
    );
}

#[test]
fn a_null_is_refused_with_its_row() {
    let mut columns = base();
    columns[0] = (
        "time",
        Arc::new(Float64Array::from(vec![
            Some(1.0),
            Some(2.0),
            None,
            Some(4.0),
            Some(5.0),
            Some(6.0),
            Some(2.5),
            Some(3.5),
        ])),
    );
    let m = refused(&frame(columns), PARAMS);
    assert_eq!(
        m,
        "column time has a null in row 2; filter or fill it before the call"
    );
    let mut columns = base();
    columns[5] = (
        "sex",
        Arc::new(StringArray::from(vec![
            Some("m"),
            None,
            Some("m"),
            Some("f"),
            Some("m"),
            Some("f"),
            Some("m"),
            Some("f"),
        ])),
    );
    let m = refused(&frame(columns), &format!("{PARAMS}by = [\"sex\"]\n"));
    assert!(m.starts_with("column sex has a null in row 1"), "{m}");
}

#[test]
fn a_missing_column_names_those_present() {
    let mut columns = base();
    columns.remove(4);
    let m = refused(&frame(columns), PARAMS);
    assert_eq!(
        m,
        "the frame has no column family; it has time, event, weight, exposed, sex"
    );
}

#[test]
fn parameters_are_checked() {
    let batch = frame(base());
    assert!(
        refused(
            &batch,
            "ages = [1.0]\ncause = 1\nreplicates = 0\nseed = 1\n"
        )
        .contains("missing field `level`")
    );
    assert!(refused(&batch, &format!("{PARAMS}cells = 3\n")).contains("unknown field `cells`"));
    assert!(refused(&batch, &PARAMS.replace("cause = 1", "cause = 0")).contains("0 is censoring"));
    assert!(
        refused(&batch, &PARAMS.replace("level = 0.95", "level = 95.0"))
            .contains("parameter level")
    );
    assert!(
        refused(&batch, &PARAMS.replace("[2.0, 4.0, 10.0]", "[2.0, nan]")).contains("not finite")
    );
    assert!(
        refused(&batch, &format!("{PARAMS}by = [\"overall\"]\n")).contains("names the whole frame")
    );
    assert!(refused(&batch, &format!("{PARAMS}by = [\"sex\", \"sex\"]\n")).contains("named twice"));
    assert!(
        refused(&batch, &PARAMS.replace("seed = 1", "seed = -1"))
            .contains("a seed from 0 to 2^64 - 1")
    );
    assert!(
        refused(&batch, &PARAMS.replace("seed = 1", "seed = \"1e3\"")).contains("a seed from 0")
    );
    let big = PARAMS.replace("seed = 1", "seed = \"18446744073709551615\"");
    assert_eq!(call("risk_difference", &batch, &big).unwrap().num_rows(), 3);
    let error = call("cox", &batch, PARAMS).unwrap_err();
    assert_eq!(error.kind, Kind::Unsupported);
}

#[test]
#[expect(
    unsafe_code,
    reason = "the round trip goes through the C data interface"
)]
fn a_frame_crosses_the_c_data_interface_unchanged() {
    let batch = frame(base());
    let mut stream = c_data::export_stream(batch.clone());
    // SAFETY: the stream was just exported and nothing else reads it.
    let back = unsafe { c_data::import_stream(&raw mut stream) }.unwrap();
    assert_eq!(back, batch);
    // The import left the stream released, so dropping it is safe.
    drop(stream);
}
