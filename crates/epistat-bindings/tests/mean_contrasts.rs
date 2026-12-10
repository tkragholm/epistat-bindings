//! Weighted means and shares of two arms over windows, pools and contrasts.
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "the test frames have a few hundred rows"
)]

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray, UInt32Array,
};
use epistat_bindings::{Kind, estimate};
use epistat_core::Seed;
use epistat_inference::bootstrap::weighted::{ArmRows, exact_mean_contrasts};
use epistat_rng::replicate_seed;

/// People at ages 18 to 21: a NEET flag, a labour status with a null and a
/// level outside the reported ones, weights and families.
fn panel() -> RecordBatch {
    let n = 400_usize;
    let age: Vec<i64> = (0..n).map(|i| 18 + (i % 4) as i64).collect();
    let exposed: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
    let weight: Vec<f64> = (0..n)
        .map(|i| {
            if i % 3 == 0 {
                1.0
            } else {
                0.5 + (i % 5) as f64 / 7.0
            }
        })
        .collect();
    let family: Vec<u32> = (0..n).map(|i| (i / 2) as u32).collect();
    let neet: Vec<Option<f64>> = (0..n)
        .map(|i| (i % 17 != 0).then(|| f64::from(u8::from((i * 7) % 5 == 0))))
        .collect();
    let status: Vec<Option<&str>> = (0..n)
        .map(|i| match i % 9 {
            0 => None,
            1 | 2 => Some("employed"),
            3 => Some("other"),
            4 | 5 => Some("neet"),
            _ => Some("in_education"),
        })
        .collect();
    let columns: Vec<(&str, ArrayRef)> = vec![
        ("age", Arc::new(Int64Array::from(age))),
        ("neet", Arc::new(Float64Array::from(neet))),
        ("status", Arc::new(StringArray::from(status))),
        ("weight", Arc::new(Float64Array::from(weight))),
        ("exposed", Arc::new(BooleanArray::from(exposed))),
        ("family", Arc::new(UInt32Array::from(family))),
    ];
    RecordBatch::try_from_iter(columns).unwrap()
}

fn texts(batch: &RecordBatch, name: &str) -> Vec<String> {
    batch
        .column_by_name(name)
        .unwrap()
        .as_string::<i32>()
        .iter()
        .map(|v| v.unwrap_or_default().to_owned())
        .collect()
}

fn doubles(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
    batch
        .column_by_name(name)
        .unwrap()
        .as_primitive::<Float64Type>()
        .iter()
        .collect()
}

fn counts(batch: &RecordBatch, name: &str) -> Vec<Option<i64>> {
    batch
        .column_by_name(name)
        .unwrap()
        .as_primitive::<Int64Type>()
        .iter()
        .collect()
}

fn row(batch: &RecordBatch, value: &str, window: &str, statistic: &str) -> usize {
    let (v, w, s) = (
        texts(batch, "value"),
        texts(batch, "window"),
        texts(batch, "statistic"),
    );
    (0..batch.num_rows())
        .find(|&i| v[i] == value && w[i] == window && s[i] == statistic)
        .unwrap_or_else(|| panic!("no row {value} {window} {statistic}"))
}

const BANDS: &str = r#"
values = ["neet"]
windows = [
    { key = "age:18", from = 18 },
    { key = "age:19", from = 19 },
    { key = "age:20", from = 20 },
    { key = "band:18-20", from = 18, to = 20 },
]
pools = [{ key = "18-20", of = ["age:18", "age:19", "age:20"] }]
contrasts = [{ key = "19-18", of = ["age:19", "age:18"] }]
replicates = 50
seed = 7
slice = "neet"
draws = true
"#;

#[test]
fn a_window_is_the_exact_mean_contrast_of_its_rows() {
    let batch = panel();
    let out = estimate("mean_contrasts", &[("rows", &batch)], BANDS).unwrap();
    // The band's rows are those at 18, 19 and 20, in the order of the frame.
    let age = batch
        .column_by_name("age")
        .unwrap()
        .as_primitive::<Int64Type>();
    let band: Vec<u32> = (0..batch.num_rows() as u32)
        .filter(|&r| (18..=20).contains(&age.value(r as usize)))
        .collect();
    let neet: Vec<f64> = doubles(&batch, "neet")
        .into_iter()
        .map(|v| v.unwrap_or(f64::NAN))
        .collect();
    let weight: Vec<f64> = doubles(&batch, "weight").into_iter().flatten().collect();
    let exposed: Vec<bool> = batch
        .column_by_name("exposed")
        .unwrap()
        .as_boolean()
        .iter()
        .map(Option::unwrap)
        .collect();
    let family: Vec<u32> = (0..batch.num_rows() as u32).map(|i| i / 2).collect();
    let rows = ArmRows::new(&weight, &family, &exposed).unwrap();
    let base = Seed(epistat_bindings::seed::slice_seed(7, "neet", 0));
    let seeds: Vec<Seed> = (0..50).map(|r| replicate_seed(base, r)).collect();
    let expected = exact_mean_contrasts(&rows, &[&neet], &[&band], &seeds).unwrap();
    let [e, c] = expected[0].arms;
    let difference = row(&out, "neet", "band:18-20", "difference");
    assert_eq!(
        doubles(&out, "estimate")[difference],
        expected[0].difference.point()
    );
    assert_eq!(
        doubles(&out, "estimate")[row(&out, "neet", "band:18-20", "exposed")],
        e.mean
    );
    assert_eq!(
        doubles(&out, "estimate")[row(&out, "neet", "band:18-20", "comparator")],
        c.mean
    );
    assert_eq!(
        counts(&out, "n_exposed")[difference],
        Some(e.observed as i64)
    );
    assert_eq!(
        counts(&out, "n_usable_comparator")[difference],
        Some(c.usable as i64)
    );
    let draws = out.column_by_name("draws").unwrap().as_list::<i32>();
    let mine: Vec<Option<f64>> = draws
        .value(difference)
        .as_primitive::<Float64Type>()
        .iter()
        .collect();
    assert_eq!(mine, expected[0].difference.draws());
}

#[test]
fn a_pool_sums_the_ages_and_a_contrast_subtracts_them() {
    let out = estimate("mean_contrasts", &[("rows", &panel())], BANDS).unwrap();
    let estimate_of =
        |w: &str, s: &str| doubles(&out, "estimate")[row(&out, "neet", w, s)].unwrap();
    for statistic in ["exposed", "comparator", "difference"] {
        let ages: f64 = ["age:18", "age:19", "age:20"]
            .iter()
            .map(|w| estimate_of(w, statistic))
            .sum();
        assert!((estimate_of("18-20", statistic) - ages).abs() < 1e-12);
    }
    let contrast = estimate_of("19-18", "difference");
    assert!(
        (contrast - (estimate_of("age:19", "difference") - estimate_of("age:18", "difference")))
            .abs()
            < 1e-15
    );
    // A contrast has no arm rows and no counts other than its draws.
    let parts = texts(&out, "part");
    let contrasts = parts.iter().filter(|p| *p == "contrast").count();
    assert_eq!(contrasts, 1);
    let at = row(&out, "neet", "19-18", "difference");
    assert_eq!(counts(&out, "n_exposed")[at], None);
    assert!(counts(&out, "replicates")[at].unwrap() > 0);
}

#[test]
fn the_shares_of_the_levels_sum_to_one_in_each_replicate() {
    let params = |levels: &str| {
        format!(
            "category = \"status\"\nlevels = [{levels}]\nreplicates = 30\nseed = 3\nslice = \"status\"\ndraws = true\n"
        )
    };
    let all = r#""in_education", "employed", "neet", "other""#;
    let out = estimate("mean_contrasts", &[("rows", &panel())], &params(all)).unwrap();
    let sum = |out: &RecordBatch, levels: &[&str], statistic: &str| -> f64 {
        levels
            .iter()
            .map(|level| doubles(out, "estimate")[row(out, level, "all", statistic)].unwrap())
            .sum()
    };
    let levels = ["in_education", "employed", "neet", "other"];
    for statistic in ["exposed", "comparator"] {
        assert!((sum(&out, &levels, statistic) - 1.0).abs() < 1e-12);
    }
    // The differences of the shares sum to zero in each replicate.
    let list = out.column_by_name("draws").unwrap().as_list::<i32>();
    for r in 0..30 {
        let total: f64 = levels
            .iter()
            .map(|level| {
                list.value(row(&out, level, "all", "difference"))
                    .as_primitive::<Float64Type>()
                    .value(r)
            })
            .sum();
        assert!(total.abs() < 1e-12, "{total}");
    }
    // A level left out of `levels` stays in every share's denominator.
    let three = estimate(
        "mean_contrasts",
        &[("rows", &panel())],
        &params(r#""in_education", "employed", "neet""#),
    )
    .unwrap();
    let in_education =
        |out: &RecordBatch| doubles(out, "estimate")[row(out, "in_education", "all", "exposed")];
    assert_eq!(in_education(&three), in_education(&out));
    // A null status is in no share: the observed rows leave it out.
    let n = counts(&out, "n_exposed")[row(&out, "neet", "all", "difference")].unwrap();
    assert_eq!(
        n,
        (0..400).filter(|i| i % 3 == 0 && i % 9 != 0).count() as i64
    );
}

#[test]
fn seeding_by_slice_takes_each_replicates_own_seed() {
    let base = r#"
values = ["neet"]
replicates = 5
seed = 11
slice = "x"
draws = true
"#;
    let batch = panel();
    let a = estimate("mean_contrasts", &[("rows", &batch)], base).unwrap();
    let b = estimate(
        "mean_contrasts",
        &[("rows", &batch)],
        &format!("{base}seeding = \"slice\"\n"),
    )
    .unwrap();
    assert_eq!(doubles(&a, "estimate"), doubles(&b, "estimate"));
    let draws = |out: &RecordBatch| -> Vec<Option<f64>> {
        out.column_by_name("draws")
            .unwrap()
            .as_list::<i32>()
            .value(0)
            .as_primitive::<Float64Type>()
            .iter()
            .collect()
    };
    assert_ne!(draws(&a), draws(&b));
}

#[test]
fn a_unit_with_several_rows_in_a_window_counts_once() {
    let panel = panel();
    let params = "category = \"status\"\nlevels = [\"employed\", \"neet\"]\n\
        windows = [{ key = \"all\", from = 18, to = 21 }, { key = \"18\", from = 18 }]\n\
        pools = [{ key = \"both\", of = [\"all\", \"18\"] }]\nreplicates = 0\nseed = 1\n";
    let without = estimate("mean_contrasts", &[("rows", &panel)], params).unwrap();
    assert!(
        counts(&without, "n_units_exposed")
            .iter()
            .all(Option::is_none)
    );
    // Two rows to a family, which is the unit here.
    let with = format!("{params}unit = \"family\"\n");
    let result = estimate("mean_contrasts", &[("rows", &panel)], &with).unwrap();
    assert_eq!(doubles(&result, "estimate"), doubles(&without, "estimate"));
    let of = |level: &str, window: &str, name: &str| {
        counts(&result, name)[row(&result, level, window, "difference")]
    };
    let families = |keep: &dyn Fn(usize) -> bool| {
        let found: std::collections::BTreeSet<usize> = (0..400)
            .filter(|i| i % 9 != 0 && keep(*i))
            .map(|i| i / 2)
            .collect();
        Some(i64::try_from(found.len()).unwrap())
    };
    for level in ["employed", "neet"] {
        assert_eq!(
            of(level, "all", "n_units_exposed"),
            families(&|i| i % 3 == 0)
        );
        assert_eq!(
            of(level, "all", "n_units_comparator"),
            families(&|i| i % 3 != 0)
        );
        assert_eq!(
            of(level, "18", "n_units_comparator"),
            families(&|i| i % 3 != 0 && i % 4 == 0)
        );
        assert_eq!(of(level, "both", "n_units_exposed"), None);
    }
    assert!(of("neet", "all", "n_units_comparator") < of("neet", "all", "n_comparator"));
}

#[test]
fn bad_parameters_are_refused() {
    let batch = panel();
    for (params, says) in [
        ("replicates = 0\nseed = 1\n", "values"),
        (
            "values = [\"neet\"]\ncategory = \"status\"\nlevels = [\"a\"]\nreplicates = 0\nseed = 1\n",
            "category",
        ),
        (
            "values = [\"neet\"]\npools = [{ key = \"p\", of = [\"nope\"] }]\nreplicates = 0\nseed = 1\n",
            "nope",
        ),
        (
            "values = [\"neet\"]\ncontrasts = [{ key = \"c\", of = [\"all\"] }]\nreplicates = 0\nseed = 1\n",
            "not two",
        ),
        (
            "values = [\"neet\"]\nwindows = [{ key = \"w\", from = 20, to = 18 }]\nreplicates = 0\nseed = 1\n",
            "not a range",
        ),
        (
            "values = [\"neet\"]\nseeding = \"slice\"\nreplicates = 0\nseed = 1\n",
            "slice",
        ),
    ] {
        let error = estimate("mean_contrasts", &[("rows", &batch)], params).unwrap_err();
        assert_eq!(error.kind, Kind::Input, "{params}");
        assert!(error.message.contains(says), "{params}: {}", error.message);
    }
}

#[test]
fn an_undefined_window_is_null_not_nan() {
    let params = r#"
values = ["neet"]
windows = [{ key = "age:40", from = 40 }]
pools = [{ key = "p", of = ["age:40"] }]
replicates = 5
seed = 1
"#;
    let out = estimate("mean_contrasts", &[("rows", &panel())], params).unwrap();
    let estimates = doubles(&out, "estimate");
    assert!(estimates.iter().all(Option::is_none));
    assert_eq!(counts(&out, "n_exposed")[0], Some(0));
    assert!(
        out.column_by_name("draws").unwrap().is_null(0) || counts(&out, "replicates")[0] == Some(0)
    );
}
