//! The risk difference call: its numbers against the estimator run directly,
//! and what it refuses.

use std::sync::Arc;

use arrow_array::types::Int32Type;
use arrow_array::{
    Array, ArrayRef, BooleanArray, DictionaryArray, Float64Array, Int32Array, Int64Array,
    RecordBatch, StringArray, StringViewArray,
};
use epistat_bindings::seed::slice_seed;
use epistat_bindings::{Kind, c_data, call};
use epistat_core::{Bootstrap, CaseWeights, Seed, StandardErrors};
use epistat_rng::replicate_seed;
use epistat_survival::aalen_johansen::Draw;
use epistat_survival::engine::SurvData;
use epistat_survival::engine::aalen_johansen::{
    BootstrapOptions, RowWindows, cell_risk_differences,
};
use epistat_survival::{AalenJohansen, Surv};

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
        .weights(CaseWeights::new(weight).unwrap())
        .build()
        .unwrap();
    let curves = AalenJohansen::new(Surv::engine())
        .se(StandardErrors::None)
        .fit_data(&data, None)
        .unwrap()
        .into_curves();
    let cause = curves.causes().iter().position(|&c| c == 1).unwrap();
    curves
        .time()
        .iter()
        .zip(&curves.cif()[cause])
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

fn whole(batch: &RecordBatch, name: &str) -> Vec<i64> {
    let column = batch.column_by_name(name).unwrap();
    let values = column.as_any().downcast_ref::<Int64Array>().unwrap();
    values.values().to_vec()
}

#[test]
fn each_row_has_the_arms_their_sizes_and_their_events_by_the_age() {
    let params = format!("{PARAMS}by = [\"sex\"]\n");
    let result = call("risk_difference", &frame(base()), &params).unwrap();
    let (exposed, comparator) = (floats(&result, "exposed"), floats(&result, "comparator"));
    for (i, estimate) in floats(&result, "estimate").into_iter().enumerate() {
        let difference = exposed[i].zip(comparator[i]).map(|(e, c)| e - c);
        assert_eq!(difference.map(f64::to_bits), estimate.map(f64::to_bits));
    }
    // Rows are counted whatever their weight: the whole frame, then f and m.
    assert_eq!(whole(&result, "n_exposed"), [4, 4, 4, 2, 2, 2, 2, 2, 2]);
    assert_eq!(whole(&result, "n_comparator"), [4, 4, 4, 2, 2, 2, 2, 2, 2]);
    assert_eq!(
        whole(&result, "events_exposed"),
        [1, 2, 2, 0, 1, 1, 1, 1, 1]
    );
    assert_eq!(
        whole(&result, "events_comparator"),
        [0, 1, 2, 0, 0, 1, 0, 1, 1]
    );
    assert_eq!(whole(&result, "replicates"), [50; 9]);
}

#[test]
fn a_cell_without_an_arm_has_its_counts_and_no_replicate() {
    let mut columns = base();
    columns[5] = (
        "sex",
        Arc::new(StringArray::from(vec![
            "m", "m", "m", "m", "m", "m", "m", "f",
        ])),
    );
    let params = format!("{PARAMS}by = [\"sex\"]\noverall = false\n");
    let result = call("risk_difference", &frame(columns), &params).unwrap();
    assert_eq!(whole(&result, "n_exposed")[..3], [0; 3]);
    assert_eq!(whole(&result, "n_comparator")[..3], [1; 3]);
    assert_eq!(whole(&result, "replicates")[..3], [0; 3]);
    assert_eq!(floats(&result, "comparator")[..3], [None; 3]);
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

fn draws(batch: &RecordBatch) -> Vec<Option<Vec<f64>>> {
    let column = batch.column_by_name("draws").unwrap();
    let lists = column
        .as_any()
        .downcast_ref::<arrow_array::ListArray>()
        .unwrap();
    (0..lists.len())
        .map(|i| {
            lists.is_valid(i).then(|| {
                let values = lists.value(i);
                let values = values.as_any().downcast_ref::<Float64Array>().unwrap();
                values.values().to_vec()
            })
        })
        .collect()
}

/// The rows of `batch` whose `sex` is `level`, as a frame of their own.
fn only(batch: &RecordBatch, level: &str) -> RecordBatch {
    let sex = batch
        .column_by_name("sex")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let keep = BooleanArray::from(
        sex.iter()
            .map(|v| Some(v == Some(level)))
            .collect::<Vec<_>>(),
    );
    arrow_select::filter::filter_record_batch(batch, &keep).unwrap()
}

/// The draws of the rows of `level`, or of every row, bootstrapped alone from
/// `seed` by the estimator run directly.
fn direct_draws(level: Option<&str>, seed: u64) -> Vec<Option<Vec<f64>>> {
    let batch = frame(base());
    let batch = level.map_or_else(|| batch.clone(), |level| only(&batch, level));
    let column = |name: &str| batch.column_by_name(name).unwrap().clone();
    let time = column("time");
    let time = time
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .values();
    let event = column("event");
    let event = event
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values();
    let weight = column("weight");
    let weight = weight
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .values();
    let family = column("family");
    let family: Vec<u32> = family
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .iter()
        .map(|&f| u32::try_from(f).unwrap())
        .collect();
    let exposed = column("exposed");
    let exposed: Vec<bool> = exposed
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap()
        .values()
        .iter()
        .collect();
    let data = SurvData::builder(time, event)
        .n_codes(2)
        .weights(CaseWeights::new(weight).unwrap())
        .cluster(&family)
        .build()
        .unwrap();
    let n = u32::try_from(batch.num_rows()).unwrap();
    let window = RowWindows::new((0..n).collect(), vec![0, n], batch.num_rows(), "cell").unwrap();
    let cell = cell_risk_differences(
        &data,
        &exposed,
        &window,
        Bootstrap::new(50, Seed(seed)),
        &[2.0, 4.0, 10.0],
        1,
        &BootstrapOptions::new(Draw::PerCell),
    )
    .unwrap()
    .remove(0);
    cell.estimates()
        .iter()
        .zip(cell.draws())
        .map(|(estimate, values)| estimate.map(|_| values.clone()))
        .collect()
}

/// The draws of each row of the result, kept only where there is an
/// estimate, as [`direct_draws`] gives them.
fn defined_draws(batch: &RecordBatch) -> Vec<Option<Vec<f64>>> {
    draws(batch)
        .into_iter()
        .zip(floats(batch, "estimate"))
        .map(|(values, estimate)| estimate.and(values))
        .collect()
}

#[test]
fn a_per_cell_draw_bootstraps_each_cell_alone_from_its_seed() {
    let batch = frame(base());
    let params = format!("{PARAMS}draws = true\ndraw = \"per_cell\"\nby = [\"sex\"]\n");
    let result = defined_draws(&call("risk_difference", &batch, &params).unwrap());
    // Cells in order: the whole frame, f, m; cell c from replicate_seed(1, c).
    assert_eq!(
        result[..3],
        direct_draws(None, replicate_seed(Seed(1), 0).value())[..]
    );
    assert_eq!(
        result[3..6],
        direct_draws(Some("f"), replicate_seed(Seed(1), 1).value())[..]
    );
    assert_eq!(
        result[6..],
        direct_draws(Some("m"), replicate_seed(Seed(1), 2).value())[..]
    );
    let shared = call(
        "risk_difference",
        &batch,
        &format!("{PARAMS}draws = true\nby = [\"sex\"]\n"),
    )
    .unwrap();
    assert_ne!(defined_draws(&shared)[3..], result[3..]);
}

#[test]
fn a_slice_names_the_seed_of_the_draw_and_of_each_cell() {
    let batch = frame(base());
    let with = |params: &str| call("risk_difference", &batch, params).unwrap();
    let plain = format!("{PARAMS}draws = true\n");
    let seed = slice_seed(1, "study:outcome", 0);
    assert_eq!(
        with(&format!("{plain}slice = \"study:outcome\"\n")),
        with(&plain.replace("seed = 1", &format!("seed = {seed}")))
    );
    let per_cell =
        format!("{plain}draw = \"per_cell\"\nby = [\"sex\"]\nslice = \"sub:{{axis}}:outcome\"\n");
    let result = defined_draws(&with(&per_cell));
    let named = |slice: &str| slice_seed(1, slice, 0);
    assert_eq!(
        result[..3],
        direct_draws(None, named("sub:all:outcome:all"))[..]
    );
    assert_eq!(
        result[3..6],
        direct_draws(Some("f"), named("sub:sex:outcome:f"))[..]
    );
    assert_eq!(
        result[6..],
        direct_draws(Some("m"), named("sub:sex:outcome:m"))[..]
    );
    // Without the whole frame, the levels keep their seeds.
    let levels = defined_draws(&with(&format!("{per_cell}overall = false\n")));
    assert_eq!(levels[..], result[3..]);
    // A slice that places the level is the whole name of the cell's seed.
    let placed = per_cell.replace("sub:{axis}:outcome", "sub:{level}:outcome");
    let placed = defined_draws(&with(&placed));
    assert_eq!(
        placed[..3],
        direct_draws(None, named("sub:all:outcome"))[..]
    );
    assert_eq!(
        placed[3..6],
        direct_draws(Some("f"), named("sub:f:outcome"))[..]
    );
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
            "ages = [1.0]\ncause = 1\nreplicates = 0\nlevel = 0.95\n"
        )
        .contains("missing field `seed`")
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
    assert!(refused(&batch, &format!("{PARAMS}overall = false\n")).contains("there is no cell"));
    assert!(
        refused(
            &batch,
            &format!("{PARAMS}draw = \"per_cell\"\nslice = \"s\"\nby = [\"sex\", \"family\"]\n")
        )
        .contains("{axis}")
    );
    assert!(refused(&batch, &format!("{PARAMS}draw = \"pairs\"\n")).contains("unknown variant"));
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

/// The base frame with a stratum key and an axis read on the exposed only.
fn standardised() -> RecordBatch {
    let mut columns = base();
    columns.push((
        "key",
        Arc::new(StringArray::from(vec![
            "a", "a", "b", "b", "a", "b", "a", "c",
        ])),
    ));
    columns.push((
        "group",
        Arc::new(StringArray::from(vec![
            Some("x"),
            Some("y"),
            Some("x"),
            Some("x"),
            None,
            None,
            None,
            None,
        ])),
    ));
    frame(columns)
}

fn rows(batch: &RecordBatch, keep: &[usize]) -> RecordBatch {
    let mask = BooleanArray::from(
        (0..batch.num_rows())
            .map(|r| Some(keep.contains(&r)))
            .collect::<Vec<_>>(),
    );
    arrow_select::filter::filter_record_batch(batch, &mask).unwrap()
}

#[test]
fn a_standardised_level_holds_the_comparators_of_its_exposeds_strata() {
    let batch = standardised();
    let params = format!(
        "{PARAMS}by = [\"group\"]\noverall = false\nstratum = [\"key\"]\ndraw = \"per_cell\"\n\
         draws = true\n"
    );
    let result = call("risk_difference", &batch, &params).unwrap();
    assert_eq!(texts(&result, "level"), ["x", "x", "x", "y", "y", "y"]);
    // Level x: exposed rows 0, 2 and 3 occupy strata a and b, so comparators
    // 4, 5 and 6 join; level y: exposed row 1 in a, with comparators 4 and 6.
    for (level, keep, at) in [("x", vec![0, 2, 3, 4, 5, 6], 0), ("y", vec![1, 4, 6], 3)] {
        let alone = call(
            "risk_difference",
            &rows(&batch, &keep),
            &format!("{PARAMS}draw = \"per_cell\"\ndraws = true\n"),
        )
        .unwrap();
        assert_eq!(
            floats(&result, "estimate")[at..at + 3],
            floats(&alone, "estimate")[..],
            "{level}"
        );
        if level == "x" {
            assert_eq!(draws(&result)[..3], draws(&alone)[..], "{level}");
        }
    }
}
