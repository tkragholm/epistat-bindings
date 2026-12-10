//! The Markov test call: its numbers against the test run directly on an
//! arm's repaired stays, its seeds, its qualifying states, and what it
//! refuses.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, RecordBatch, StringArray,
};
use epistat_bindings::seed::slice_seed;
use epistat_bindings::{Kind, call};
use epistat_core::{Bootstrap, Seed};
use epistat_survival::engine::markov::{self, MarkovOptions};
use epistat_survival::multistate::Stays;

/// Ten people in each arm moving between a, b and c: some move a to b and
/// back, one changes state twice at one instant, one returns in another
/// state after a gap.
fn stays() -> RecordBatch {
    let mut id = Vec::new();
    let mut start = Vec::new();
    let mut stop = Vec::new();
    let mut from = Vec::new();
    let mut to = Vec::new();
    let mut exposed = Vec::new();
    let mut push = |person: i32, a: f64, b: f64, s: &'static str, t: &'static str, arm: bool| {
        id.push(person);
        start.push(a);
        stop.push(b);
        from.push(s);
        to.push(t);
        exposed.push(arm);
    };
    for arm in [true, false] {
        let base = if arm { 0 } else { 100 };
        for k in 0..10 {
            let person = base + k;
            let shift = f64::from(k) * 0.1 + if arm { 0.0 } else { 0.05 };
            match k % 4 {
                0 => {
                    push(person, 0.0, 1.0 + shift, "a", "b", arm);
                    push(person, 1.0 + shift, 3.0 + shift, "b", "a", arm);
                    push(person, 3.0 + shift, 6.0, "a", "gone", arm);
                }
                1 => {
                    push(person, 0.0, 2.0 + shift, "c", "a", arm);
                    push(person, 2.0 + shift, 4.0 + shift, "a", "b", arm);
                    push(person, 4.0 + shift, 6.0, "b", "gone", arm);
                }
                2 => {
                    push(person, 0.0, 1.5 + shift, "a", "c", arm);
                    // c is left again at the instant it is entered.
                    push(person, 1.5 + shift, 1.5 + shift, "c", "b", arm);
                    push(person, 1.5 + shift, 6.0, "b", "gone", arm);
                }
                _ => {
                    push(person, 0.0, 2.5 + shift, "a", "gone", arm);
                    // A return in another state after a gap.
                    push(person, 3.5 + shift, 6.0, "b", "a", arm);
                }
            }
        }
    }
    let column = |values: ArrayRef| values;
    RecordBatch::try_from_iter(vec![
        ("id", column(Arc::new(Int32Array::from(id)))),
        ("start", column(Arc::new(Float64Array::from(start)))),
        ("stop", column(Arc::new(Float64Array::from(stop)))),
        ("from", column(Arc::new(StringArray::from(from)))),
        ("to", column(Arc::new(StringArray::from(to)))),
        ("exposed", column(Arc::new(BooleanArray::from(exposed)))),
    ])
    .unwrap()
}

const PARAMS: &str = "states = [\"a\", \"b\", \"c\"]\n\
                      transitions = [[\"a\", \"b\"], [\"b\", \"c\"]]\n\
                      landmarks = [1.0, 2.0, 3.0]\n\
                      replicates = 50\nseed = 9\n";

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

/// The test of a to b run directly on the exposed arm's stays, as ranks
/// with a = 0, b = 1, c = 2 and 3 outside the space.
fn direct(seed: u64) -> epistat_survival::MarkovTest {
    // The whole exposed arm, in the frame's order.
    let batch = stays();
    let id: Vec<u32> = batch
        .column_by_name("id")
        .unwrap()
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .iter()
        .map(|&v| u32::try_from(v).unwrap())
        .collect();
    let rank = |s: &str| match s {
        "a" => 0,
        "b" => 1,
        "c" => 2,
        _ => 3,
    };
    let from: Vec<u32> = texts(&batch, "from").iter().map(|s| rank(s)).collect();
    let to: Vec<u32> = texts(&batch, "to").iter().map(|s| rank(s)).collect();
    let start: Vec<f64> = floats(&batch, "start").into_iter().flatten().collect();
    let stop: Vec<f64> = floats(&batch, "stop").into_iter().flatten().collect();
    let arm = batch
        .column_by_name("exposed")
        .unwrap()
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap()
        .clone();
    let keep: Vec<usize> = (0..batch.num_rows()).filter(|&r| arm.value(r)).collect();
    let pick_u = |v: &[u32]| keep.iter().map(|&r| v[r]).collect::<Vec<_>>();
    let pick_f = |v: &[f64]| keep.iter().map(|&r| v[r]).collect::<Vec<_>>();
    let (person, from, to) = (pick_u(&id), pick_u(&from), pick_u(&to));
    let (start, stop) = (pick_f(&start), pick_f(&stop));
    let data = Stays {
        person: &person,
        start: &start,
        stop: &stop,
        from: &from,
        to: &to,
        weight: None,
        cluster: None,
    }
    .data(3)
    .unwrap();
    // b and c lead into a, so the qualifying states of a to b are all three.
    markov::test(
        &data.as_data(),
        &[1, 2, 3],
        2,
        &[1.0, 2.0, 3.0],
        Bootstrap::new(50, Seed(seed)),
        &MarkovOptions::default(),
    )
    .unwrap()
}

#[test]
fn the_exposed_arm_is_the_test_on_its_repaired_stays() {
    let result = call("markov_test", &stays(), &format!("{PARAMS}slice = \"m\"\n")).unwrap();
    let arm = texts(&result, "arm");
    let from = texts(&result, "from");
    let rows: Vec<usize> = (0..result.num_rows())
        .filter(|&r| arm[r] == "exposed" && from[r] == "a")
        .collect();
    let expected = direct(slice_seed(9, "m|a|b|True", 0));
    assert_eq!(rows.len(), 3 * 3);
    let qualifying = texts(&result, "qualifying");
    assert_eq!(
        rows.iter()
            .map(|&r| qualifying[r].as_str())
            .collect::<Vec<_>>(),
        ["a", "b", "c", "a", "b", "c", "a", "b", "c"]
    );
    let trace = floats(&result, "trace");
    let variance = floats(&result, "variance");
    let statistic = floats(&result, "statistic");
    let p_value = floats(&result, "p_value");
    for (slot, &r) in rows.iter().enumerate() {
        assert_eq!(trace[r], Some(expected.trace()[slot]));
        assert_eq!(variance[r], Some(expected.variance()[slot]));
        assert_eq!(statistic[r], expected.statistic()[slot % 3]);
        assert_eq!(p_value[r], expected.p_value()[slot % 3]);
    }
}

#[test]
fn without_a_slice_each_transition_and_arm_has_its_own_stream() {
    let result = call("markov_test", &stays(), PARAMS).unwrap();
    let arm = texts(&result, "arm");
    let from = texts(&result, "from");
    let first = (0..result.num_rows())
        .find(|&r| arm[r] == "exposed" && from[r] == "a")
        .unwrap();
    let expected = direct(epistat_rng::replicate_seed(Seed(9), 0).value());
    assert_eq!(floats(&result, "p_value")[first], expected.p_value()[0]);
}

#[test]
fn a_transition_that_never_happens_has_no_rows_and_an_undefined_trace_is_null() {
    let result = call("markov_test", &stays(), PARAMS).unwrap();
    // No stay moves from b to c.
    assert!(texts(&result, "from").iter().all(|f| f == "a"));
    let variance = floats(&result, "variance");
    let normalised = floats(&result, "normalised_trace");
    for (v, n) in variance.iter().zip(&normalised) {
        assert_eq!(v.unwrap() > 0.0, n.is_some());
    }
}

#[test]
fn refusals_name_what_is_wrong() {
    let frame = stays();
    let refused = |params: &str| {
        let error = call("markov_test", &frame, params).unwrap_err();
        assert_eq!(error.kind, Kind::Input);
        error.message
    };
    let message = refused(&PARAMS.replace("[\"b\", \"c\"]]", "[\"b\", \"b\"]]"));
    assert!(message.contains("to itself"), "{message}");
    let message = refused(&PARAMS.replace("[\"b\", \"c\"]]", "[\"b\", \"d\"]]"));
    assert!(
        message.contains("\"d\" is not one of the states"),
        "{message}"
    );
    let message = refused(
        &PARAMS
            .replace("[\"a\", \"b\", \"c\"]", "[\"a\", \"b\", \"d\"]")
            .replace(", [\"b\", \"c\"]]", "]"),
    );
    assert!(message.contains("column from"), "{message}");
    let message = refused(&PARAMS.replace("[1.0, 2.0, 3.0]", "[40.0, 50.0]"));
    assert!(message.contains("different time axes"), "{message}");
}
