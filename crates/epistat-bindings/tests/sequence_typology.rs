//! The sequence typology call: its types against the report run directly,
//! the number of types, and what it refuses.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
};
use epistat_bindings::seed::slice_seed;
use epistat_bindings::{Kind, call};
use epistat_core::{Bootstrap, Seed};
use epistat_sequences::typology::Validation;
use epistat_sequences::{Distance, FitSettings, People, SequenceSet, typology_report};
use epistat_stats::sum::decimal::FixedPoint;

const COURSES: [&str; 5] = ["aaabbb", "aaaaab", "accccc", "abbbbb", "cccccc"];

/// 90 people in families of three, each on one of five courses with a
/// change at one position for every seventh person.
fn people(courses: &[&str]) -> RecordBatch {
    let (mut sequence, mut weight, mut exposed, mut family) = (vec![], vec![], vec![], vec![]);
    for i in 0..90_usize {
        let mut course: Vec<char> = courses[(i * 7 / 3) % courses.len()].chars().collect();
        if i % 7 == 0 {
            let at = (i / 7) % course.len();
            course[at] = 'b';
        }
        sequence.push(course.into_iter().collect::<String>());
        let is_exposed = i % 3 == 0;
        exposed.push(is_exposed);
        weight.push(if is_exposed { 1.0 } else { 0.5 });
        family.push(i32::try_from(i / 3).unwrap());
    }
    let column = |values: ArrayRef| values;
    RecordBatch::try_from_iter(vec![
        ("sequence", column(Arc::new(StringArray::from(sequence)))),
        ("weight", column(Arc::new(Float64Array::from(weight)))),
        ("exposed", column(Arc::new(BooleanArray::from(exposed)))),
        ("family", column(Arc::new(Int32Array::from(family)))),
    ])
    .unwrap()
}

const PARAMS: &str = "k = 3\ndistance = \"dhd\"\nreplicates = 30\nseed = 4\nlevel = 0.95\n\
                      slice = \"t\"\nstability_replicates = 10\n";

fn column<'a, T: 'static>(batch: &'a RecordBatch, name: &str) -> &'a T {
    batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref::<T>()
        .unwrap()
}

#[test]
fn the_types_are_the_report_on_the_frame() {
    let frame = people(&COURSES);
    let result = call("sequence_typology", &frame, PARAMS).unwrap();
    let part = column::<StringArray>(&result, "part");
    let n_types = (0..result.num_rows())
        .filter(|&r| part.value(r) == "type")
        .count();
    assert_eq!(n_types, 3);
    // The stability is checked at 2, 3 and 4 types.
    let k = column::<Int64Array>(&result, "k");
    assert_eq!(
        (n_types..result.num_rows())
            .map(|r| k.value(r))
            .collect::<Vec<_>>(),
        [2, 3, 4]
    );

    // The report run directly, the states a, b, c as ranks 0, 1, 2.
    let sequences = column::<StringArray>(&frame, "sequence");
    let encoded: Vec<u8> = (0..frame.num_rows())
        .flat_map(|r| {
            sequences
                .value(r)
                .bytes()
                .map(|b| b - b'a')
                .collect::<Vec<_>>()
        })
        .collect();
    let set = SequenceSet::new(&encoded, 6, 3, None).unwrap();
    let weight = column::<Float64Array>(&frame, "weight").values().to_vec();
    let exposed: Vec<bool> = (0..frame.num_rows()).map(|r| r % 3 == 0).collect();
    let cluster: Vec<u32> = (0..90).map(|r| r / 3).collect();
    let people = People::new(&set, &weight, &cluster, &exposed).unwrap();
    let settings = FitSettings {
        restarts: 10,
        max_iterations: 25,
        ..FitSettings::new(Distance::dynamic_hamming(), 3)
    };
    let validation = Validation {
        shares: Bootstrap::new(30, Seed(slice_seed(4, "t", 0))),
        stability: (0..10)
            .map(|r| Seed(slice_seed(4, "typology_stability", r)))
            .collect(),
        stability_types: vec![2, 3, 4],
        ..Validation::new(FixedPoint::new(15).unwrap())
    };
    let direct = typology_report(&people, &settings, Seed(4), &validation).unwrap();
    let difference = column::<Float64Array>(&result, "difference");
    for (t, share) in direct.shares.iter().enumerate() {
        assert_eq!(Some(difference.value(t)), share.difference);
    }
    let rand = column::<Float64Array>(&result, "mean_adjusted_rand");
    for (s, entry) in direct.stability.iter().enumerate() {
        let r = n_types + s;
        let ours = (!rand.is_null(r)).then(|| rand.value(r));
        assert_eq!(ours, entry.mean_adjusted_rand);
    }
}

#[test]
fn k_is_lowered_to_the_distinct_sequences_and_one_sequence_gives_no_rows() {
    let two = people(&["aaabbb", "cccccc"]);
    let params = PARAMS.replace("k = 3", "k = 9");
    let result = call("sequence_typology", &two, &params).unwrap();
    let part = column::<StringArray>(&result, "part");
    // The changed positions add distinct sequences.
    let n_types = (0..result.num_rows())
        .filter(|&r| part.value(r) == "type")
        .count();
    let k = column::<Int64Array>(&result, "k");
    assert_eq!(k.value(0), i64::try_from(n_types).unwrap());
    assert!(n_types < 9);
    let one = people(&["aaaaaa"]).slice(1, 6);
    let result = call("sequence_typology", &one, PARAMS).unwrap();
    assert_eq!(result.num_rows(), 0);
}

#[test]
fn refusals_name_the_parameter_or_the_column() {
    let frame = people(&COURSES);
    let refused = |frame: &RecordBatch, params: &str| {
        let error = call("sequence_typology", frame, params).unwrap_err();
        assert_eq!(error.kind, Kind::Input);
        error.message
    };
    let message = refused(&frame, &PARAMS.replace("dhd", "lcs"));
    assert!(message.contains("parameter distance"), "{message}");
    let message = refused(&frame, &PARAMS.replace("k = 3", "k = 1"));
    assert!(message.contains("parameter k"), "{message}");
    let ragged = people(&["aaabbb", "aaab"]);
    let message = refused(&ragged, PARAMS);
    assert!(message.contains("positions"), "{message}");
}
