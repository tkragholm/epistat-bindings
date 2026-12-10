//! The within-family call: its coefficients against the model fitted
//! directly, the rows it keeps, and what it refuses.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, RecordBatch,
};
use epistat_bindings::seed::slice_seed;
use epistat_bindings::{Kind, call};
use epistat_core::{Bootstrap, Seed};
use epistat_glm::engine::WithinData;
use epistat_glm::within::{Centre, Within};
use epistat_inference::Clusters;

/// 60 families of three, then one family of one; the second person of every
/// tenth family has no birth year.
fn people() -> RecordBatch {
    let (mut value, mut exposed, mut year, mut family) = (vec![], vec![], vec![], vec![]);
    for f in 0..61_i32 {
        let size = if f == 60 { 1 } else { 3 };
        for k in 0..size {
            let is_exposed = (f + k) % 3 == 0;
            value.push(Some(
                f64::from((f * 7 + k * 3) % 5) + if is_exposed { 1.5 } else { 0.0 },
            ));
            exposed.push(is_exposed);
            year.push((k != 1 || f % 10 != 0).then_some(f64::from(1990 + k * 2)));
            family.push(f);
        }
    }
    let column = |values: ArrayRef| values;
    RecordBatch::try_from_iter(vec![
        ("value", column(Arc::new(Float64Array::from(value)))),
        ("exposed", column(Arc::new(BooleanArray::from(exposed)))),
        ("year", column(Arc::new(Float64Array::from(year)))),
        ("family", column(Arc::new(Int32Array::from(family)))),
    ])
    .unwrap()
}

const PARAMS: &str = "value = \"value\"\nterms = [\"exposed\", \"year\"]\nreplicates = 40\n\
                      seed = 8\nlevel = 0.95\nslice = \"w\"\n";

fn floats(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
    let column = batch.column_by_name(name).unwrap();
    let values = column.as_any().downcast_ref::<Float64Array>().unwrap();
    values.iter().collect()
}

fn ints(batch: &RecordBatch, name: &str) -> Vec<i64> {
    let column = batch.column_by_name(name).unwrap();
    let values = column.as_any().downcast_ref::<Int64Array>().unwrap();
    values.values().to_vec()
}

/// The model fitted directly on the rows the call keeps.
fn direct(centre: Centre) -> Vec<Option<f64>> {
    let frame = people();
    let value = floats(&frame, "value");
    let year = floats(&frame, "year");
    let exposed = frame.column_by_name("exposed").unwrap();
    let exposed = exposed.as_any().downcast_ref::<BooleanArray>().unwrap();
    let family = frame.column_by_name("family").unwrap();
    let family = family.as_any().downcast_ref::<Int32Array>().unwrap();
    let complete: Vec<usize> = (0..frame.num_rows())
        .filter(|&r| year[r].is_some())
        .collect();
    let size = |f: i32| complete.iter().filter(|&&r| family.value(r) == f).count();
    let rows: Vec<usize> = complete
        .iter()
        .copied()
        .filter(|&r| size(family.value(r)) >= 2)
        .collect();
    let y: Vec<f64> = rows.iter().map(|&r| value[r].unwrap()).collect();
    let x: Vec<f64> = rows
        .iter()
        .map(|&r| f64::from(u8::from(exposed.value(r))))
        .collect();
    let z: Vec<f64> = rows.iter().map(|&r| year[r].unwrap()).collect();
    let codes: Vec<u32> = rows
        .iter()
        .map(|&r| u32::try_from(family.value(r)).unwrap())
        .collect();
    let ones = vec![1.0; y.len()];
    let clusters = Clusters::from_codes(&codes);
    let columns: [&[f64]; 2] = [&x, &z];
    let fit = Within::new(centre, 6)
        .bootstrap(Bootstrap::new(40, Seed(slice_seed(8, "w", 0))))
        .fit_data(
            &WithinData::builder(&y, &columns, &clusters)
                .weights(&ones)
                .build()
                .unwrap(),
        )
        .unwrap();
    fit.estimates()
        .iter()
        .map(epistat_inference::bootstrap::Replicated::point)
        .collect()
}

#[test]
fn the_coefficients_are_the_model_on_the_rows_kept() {
    let result = call("within_family", &people(), PARAMS).unwrap();
    assert_eq!(floats(&result, "estimate"), direct(Centre::Groups));
    // Six people lack a birth year, which leaves their families two each;
    // the family of one is not in the model.
    assert_eq!(ints(&result, "dropped"), [6, 6]);
    assert_eq!(ints(&result, "people"), [174, 174]);
    assert_eq!(ints(&result, "families"), [60, 60]);
    assert_eq!(ints(&result, "replicates"), [40, 40]);
    let pooled = call(
        "within_family",
        &people(),
        &format!("{PARAMS}pooled = true\n"),
    )
    .unwrap();
    assert_eq!(floats(&pooled, "estimate"), direct(Centre::Sample));
    assert_eq!(ints(&pooled, "people"), [174, 174]);
}

#[test]
fn a_term_constant_within_families_is_left_out() {
    // The birth year differs between siblings; a family number does not.
    let frame = people();
    let names = ["value", "exposed", "year", "family"];
    let mut columns: Vec<(&str, ArrayRef)> = names
        .iter()
        .map(|&name| (name, frame.column_by_name(name).unwrap().clone()))
        .collect();
    let family = frame.column_by_name("family").unwrap();
    let family = family.as_any().downcast_ref::<Int32Array>().unwrap();
    let constant: Float64Array = family.iter().map(|f| f.map(f64::from)).collect();
    columns.push(("household", Arc::new(constant)));
    let frame = RecordBatch::try_from_iter(columns).unwrap();
    let result = call(
        "within_family",
        &frame,
        &PARAMS.replace("\"year\"]", "\"household\"]"),
    )
    .unwrap();
    let estimate = floats(&result, "estimate");
    assert!(estimate[0].is_some());
    assert_eq!(estimate[1], None);
    assert_eq!(floats(&result, "lower")[1], None);
    assert_eq!(ints(&result, "replicates")[1], 0);
}

#[test]
fn no_family_of_two_gives_no_rows_and_refusals_name_the_parameter() {
    let one = people().slice(180, 1);
    let result = call("within_family", &one, PARAMS).unwrap();
    assert_eq!(result.num_rows(), 0);
    let frame = people();
    let refused = |params: &str| {
        let error = call("within_family", &frame, params).unwrap_err();
        assert_eq!(error.kind, Kind::Input);
        error.message
    };
    let message = refused(&PARAMS.replace("\"year\"]", "\"value\"]"));
    assert!(message.contains("also the value"), "{message}");
    let message = refused(&PARAMS.replace("[\"exposed\", \"year\"]", "[]"));
    assert!(message.contains("names no column"), "{message}");
    let message = refused(&format!("{PARAMS}tolerance = -1.0\n"));
    assert!(message.contains("tolerance"), "{message}");
}
