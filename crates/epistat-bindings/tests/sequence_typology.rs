//! The sequence typology call: its types and checks against the epistat
//! calls run directly, the number of types, and what it refuses.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
};
use epistat_bindings::seed::slice_seed;
use epistat_bindings::{Kind, call};
use epistat_core::{Bootstrap, Seed};
use epistat_sequences::typology::Validation;
use epistat_sequences::{
    Distance, FitSettings, NullModel, People, SequenceSet, fit_typology, null_silhouettes,
    partition_agreement, typology_report,
};
use epistat_stats::sum::compensated;
use epistat_stats::sum::decimal::FixedPoint;

const NULL_MODELS: [&str; 4] = [
    "state_independence",
    "first_order_markov",
    "randomised_sequencing",
    "randomised_duration",
];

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

/// The rows of `part`, in order.
fn rows_of(result: &RecordBatch, part: &str) -> Vec<usize> {
    let parts = column::<StringArray>(result, "part");
    (0..result.num_rows())
        .filter(|&r| parts.value(r) == part)
        .collect()
}

fn optional(array: &Float64Array, r: usize) -> Option<f64> {
    (!array.is_null(r)).then(|| array.value(r))
}

/// The frame's sequences as ranks, the distinct sequences heaviest first,
/// and their summed weights, as the report fits them.
fn fitted(frame: &RecordBatch) -> (Vec<u8>, Vec<f64>, Vec<u8>, Vec<f64>) {
    let sequences = column::<StringArray>(frame, "sequence");
    let encoded: Vec<u8> = (0..frame.num_rows())
        .flat_map(|r| {
            sequences
                .value(r)
                .bytes()
                .map(|b| b - b'a')
                .collect::<Vec<_>>()
        })
        .collect();
    let weight = column::<Float64Array>(frame, "weight").values().to_vec();
    let set = SequenceSet::new(&encoded, 6, 3, None).unwrap();
    let exposed: Vec<bool> = (0..frame.num_rows()).map(|r| r % 3 == 0).collect();
    let cluster: Vec<u32> = (0..90).map(|r| r / 3).collect();
    let people = People::new(&set, &weight, &cluster, &exposed).unwrap();
    let settings = FitSettings {
        restarts: 10,
        max_iterations: 25,
        ..FitSettings::new(Distance::dynamic_hamming(), 3)
    };
    let report = typology_report(
        &people,
        &settings,
        Seed(4),
        &Validation::new(FixedPoint::new(15).unwrap()),
    )
    .unwrap();
    let distinct: Vec<u8> = report
        .distinct
        .iter()
        .flat_map(|&p| set.at(p as usize).to_vec())
        .collect();
    (encoded, weight, distinct, report.weights)
}

const CHECKS: &str = "k = 3\ndistance = \"dhd\"\nreplicates = 0\nseed = 4\nlevel = 0.95\n\
                      null_replicates = 12\nquality_types = [2, 3, 5]\n\
                      sensitivity_distance = \"om\"\nassignments = true\n";

#[test]
fn the_null_models_are_the_null_silhouettes_of_each_number_of_types() {
    let frame = people(&COURSES);
    let result = call("sequence_typology", &frame, CHECKS).unwrap();
    let (encoded, weight, distinct, weights) = fitted(&frame);
    let set = SequenceSet::new(&encoded, 6, 3, None).unwrap();
    let fitted = SequenceSet::new(&distinct, 6, 3, None).unwrap();
    let nulls = rows_of(&result, "null");
    assert_eq!(nulls.len(), 12, "three numbers of types, four models");
    let k = column::<Int64Array>(&result, "k");
    let model = column::<StringArray>(&result, "null_model");
    let silhouette = column::<Float64Array>(&result, "silhouette");
    let mean = column::<Float64Array>(&result, "null_mean");
    let sd = column::<Float64Array>(&result, "null_sd");
    let max = column::<Float64Array>(&result, "null_max");
    let p = column::<Float64Array>(&result, "p_value");
    let replicates = column::<Int64Array>(&result, "replicates");
    let degenerate = column::<Int64Array>(&result, "degenerate");
    let exceeds = column::<BooleanArray>(&result, "exceeds_every_replicate");
    for (i, &r) in nulls.iter().enumerate() {
        let t = [2, 3, 4][i / 4];
        assert_eq!(k.value(r), i64::try_from(t).unwrap());
        assert_eq!(model.value(r), NULL_MODELS[i % 4]);
        let settings = FitSettings {
            restarts: 10,
            max_iterations: 25,
            ..FitSettings::new(Distance::dynamic_hamming(), t)
        };
        let observed = fit_typology(&fitted, &weights, &settings, Seed(4))
            .unwrap()
            .silhouette;
        assert_eq!(optional(silhouette, r), observed);
        let drawn = null_silhouettes(
            &set,
            &weight,
            NullModel::ALL[i % 4],
            &settings,
            Bootstrap::new(12, Seed(4)),
        )
        .unwrap();
        let values: Vec<f64> = drawn.iter().flatten().copied().collect();
        let n = values.len();
        assert_eq!(replicates.value(r), i64::try_from(n).unwrap());
        assert_eq!(degenerate.value(r), i64::try_from(12 - n).unwrap());
        // Python's sum over the values, then the deviations from the mean.
        let expected_mean = compensated(values.iter().copied()) / n as f64;
        let squares = compensated(values.iter().map(|v| (v - expected_mean).powi(2)));
        assert_eq!(mean.value(r), expected_mean);
        assert_eq!(sd.value(r), (squares / (n - 1) as f64).sqrt());
        let largest = values.iter().copied().fold(f64::MIN, f64::max);
        assert_eq!(max.value(r), largest);
        let observed = observed.unwrap();
        let at_least = values.iter().filter(|&&v| v >= observed).count();
        assert_eq!(p.value(r), (1 + at_least) as f64 / (1 + n) as f64);
        assert_eq!(exceeds.value(r), observed > largest);
    }
}

#[test]
fn a_null_slice_moves_the_draws_and_the_root_seed_is_the_default() {
    let frame = people(&COURSES);
    let base = CHECKS.replace("null_replicates = 12", "null_replicates = 6");
    let default = call("sequence_typology", &frame, &base).unwrap();
    let rooted = call(
        "sequence_typology",
        &frame,
        &format!("{base}null_types = [3]\n"),
    )
    .unwrap();
    let sliced = call(
        "sequence_typology",
        &frame,
        &format!("{base}null_types = [3]\nnull_slice = \"n\"\n"),
    )
    .unwrap();
    let means = |result: &RecordBatch| -> Vec<f64> {
        let mean = column::<Float64Array>(result, "null_mean");
        rows_of(result, "null")
            .into_iter()
            .map(|r| mean.value(r))
            .collect()
    };
    assert_eq!(means(&rooted), means(&default)[4..8]);
    assert_ne!(means(&sliced), means(&rooted));
}

#[test]
fn quality_distance_and_assignment_rows_are_the_refits() {
    let frame = people(&COURSES);
    let result = call("sequence_typology", &frame, CHECKS).unwrap();
    let (_, _, distinct, weights) = fitted(&frame);
    let fitted = SequenceSet::new(&distinct, 6, 3, None).unwrap();
    let fit = |distance: Distance, k: usize| {
        let settings = FitSettings {
            restarts: 10,
            max_iterations: 25,
            ..FitSettings::new(distance, k)
        };
        fit_typology(&fitted, &weights, &settings, Seed(4)).unwrap()
    };
    let k = column::<Int64Array>(&result, "k");
    let silhouette = column::<Float64Array>(&result, "silhouette");
    let smallest = column::<Float64Array>(&result, "smallest_share");
    let quality = rows_of(&result, "quality");
    assert_eq!(
        quality.iter().map(|&r| k.value(r)).collect::<Vec<_>>(),
        [2, 3, 5]
    );
    for &r in &quality {
        let t = usize::try_from(k.value(r)).unwrap();
        let direct = fit(Distance::dynamic_hamming(), t);
        assert_eq!(optional(silhouette, r), direct.silhouette);
        let mut by_type = vec![0.0; t];
        for (&w, &label) in weights.iter().zip(&direct.attempt.labels) {
            by_type[label as usize] += w;
        }
        let total = compensated(by_type.iter().copied());
        let least = by_type.iter().copied().fold(f64::INFINITY, f64::min);
        assert_eq!(smallest.value(r), least / total);
    }

    let [d] = rows_of(&result, "distance")[..] else {
        panic!("one distance row")
    };
    let primary = fit(Distance::dynamic_hamming(), 3);
    let other = fit(Distance::optimal_matching(), 3);
    let agreement =
        partition_agreement(&primary.attempt.labels, &other.attempt.labels, &weights).unwrap();
    assert_eq!(column::<StringArray>(&result, "distance").value(d), "om");
    assert_eq!(optional(silhouette, d), other.silhouette);
    assert_eq!(
        optional(column::<Float64Array>(&result, "adjusted_rand"), d),
        agreement.adjusted_rand
    );
    assert_eq!(
        optional(column::<Float64Array>(&result, "share_agreeing"), d),
        agreement.share_agreeing
    );
    assert_eq!(
        column::<Int64Array>(&result, "distinct_sequences").value(d),
        i64::try_from(weights.len()).unwrap()
    );

    let assigned = rows_of(&result, "assignment");
    assert_eq!(assigned.len(), frame.num_rows());
    let row = column::<Int64Array>(&result, "row");
    assert!(
        assigned
            .iter()
            .enumerate()
            .all(|(i, &r)| row.value(r) == i64::try_from(i).unwrap())
    );
}

#[test]
fn a_reference_is_compared_over_the_people_that_have_one() {
    let frame = people(&COURSES);
    let result = call("sequence_typology", &frame, CHECKS).unwrap();
    let type_ = column::<Int64Array>(&result, "type");
    let own: Vec<Option<i64>> = rows_of(&result, "assignment")
        .into_iter()
        .enumerate()
        .map(|(i, r)| (i % 4 != 0).then(|| type_.value(r) + 10))
        .collect();
    let schema = frame.schema();
    let with_reference = |reference: Vec<Option<i64>>| {
        let mut columns: Vec<(&str, ArrayRef)> = schema
            .fields()
            .iter()
            .zip(frame.columns())
            .map(|(f, c)| (f.name().as_str(), c.clone()))
            .collect();
        columns.push(("reference", Arc::new(Int64Array::from(reference))));
        RecordBatch::try_from_iter(columns).unwrap()
    };
    let params = "k = 3\ndistance = \"dhd\"\nreplicates = 0\nseed = 4\nlevel = 0.95\n";
    let same = call("sequence_typology", &with_reference(own), params).unwrap();
    let [a] = rows_of(&same, "agreement")[..] else {
        panic!("one agreement row")
    };
    assert_eq!(column::<Float64Array>(&same, "adjusted_rand").value(a), 1.0);
    assert_eq!(
        column::<Float64Array>(&same, "share_agreeing").value(a),
        1.0
    );
    assert_eq!(column::<Int64Array>(&same, "people").value(a), 67);

    // Each cell of reference and type is the fixed-point sum of its people.
    let shuffled: Vec<Option<i64>> = (0..90).map(|i| Some(i64::from(i % 2 == 0))).collect();
    let other = call(
        "sequence_typology",
        &with_reference(shuffled.clone()),
        params,
    )
    .unwrap();
    let assigned: Vec<u32> = rows_of(&result, "assignment")
        .into_iter()
        .map(|r| u32::try_from(type_.value(r)).unwrap())
        .collect();
    let weight = column::<Float64Array>(&frame, "weight").values();
    let sums = FixedPoint::new(15).unwrap();
    let mut cells = std::collections::BTreeMap::new();
    for ((reference, &t), &w) in shuffled.iter().zip(&assigned).zip(weight.iter()) {
        let reference = u32::try_from(reference.unwrap()).unwrap();
        sums.add(cells.entry((reference, t)).or_insert(0_i128), w)
            .unwrap();
    }
    let first: Vec<u32> = cells.keys().map(|&(a, _)| a).collect();
    let second: Vec<u32> = cells.keys().map(|&(_, b)| b).collect();
    let totals: Vec<f64> = cells.values().map(|&c| sums.value(c).unwrap()).collect();
    let expected = partition_agreement(&first, &second, &totals).unwrap();
    let [a] = rows_of(&other, "agreement")[..] else {
        panic!("one agreement row")
    };
    assert_eq!(
        optional(column::<Float64Array>(&other, "adjusted_rand"), a),
        expected.adjusted_rand
    );
    assert_eq!(
        optional(column::<Float64Array>(&other, "share_agreeing"), a),
        expected.share_agreeing
    );
}

#[test]
fn a_check_of_fewer_than_two_types_is_refused() {
    let frame = people(&COURSES);
    for key in ["null_types", "quality_types"] {
        let error = call(
            "sequence_typology",
            &frame,
            &format!("{CHECKS}{key} = [1]\n"),
        )
        .unwrap_err();
        assert!(error.message.contains(key), "{}", error.message);
    }
    let error = call(
        "sequence_typology",
        &frame,
        &CHECKS.replace("\"om\"", "\"lcs\""),
    )
    .unwrap_err();
    assert!(
        error.message.contains("sensitivity_distance"),
        "{}",
        error.message
    );
}
