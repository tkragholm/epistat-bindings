//! Counts, shares, means and standard deviations by the levels of columns.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, RecordBatch, StringArray, UInt64Array,
};
use epistat_bindings::{Kind, estimate, plan, spec};

const EXAMPLE: &str = include_str!("data/example.toml");

/// Eight people in three cells: 2001 a, 2001 b and 2002 a.
fn people() -> RecordBatch {
    let columns: Vec<(&str, ArrayRef)> = vec![
        (
            "year",
            Arc::new(Int32Array::from(vec![
                2002, 2001, 2001, 2001, 2001, 2002, 2001, 2001,
            ])),
        ),
        (
            "arm",
            Arc::new(StringArray::from(vec![
                "a", "b", "a", "a", "a", "a", "b", "a",
            ])),
        ),
        (
            "eligible",
            Arc::new(BooleanArray::from(vec![
                Some(false),
                Some(true),
                Some(true),
                Some(true),
                None,
                Some(false),
                Some(true),
                Some(false),
            ])),
        ),
        (
            "treated",
            Arc::new(BooleanArray::from(vec![
                Some(true),
                Some(true),
                Some(true),
                Some(false),
                Some(true),
                Some(false),
                None,
                Some(true),
            ])),
        ),
        (
            "region",
            Arc::new(StringArray::from(vec![
                Some("east"),
                None,
                Some("west"),
                Some("east"),
                None,
                Some("east"),
                None,
                Some("west"),
            ])),
        ),
        (
            "x",
            Arc::new(Float64Array::from(vec![
                Some(1.0),
                Some(0.5),
                Some(2.0),
                Some(4.0),
                Some(9.0),
                Some(0.0),
                None,
                None,
            ])),
        ),
    ];
    RecordBatch::try_from_iter(columns).unwrap()
}

const PARAMS: &str = "by = [\"year\", \"arm\"]\nflags = [\"eligible\", \"treated\"]\n\
    among = { treated = \"eligible\" }\ncategories = [\"region\"]\nvalues = [\"x\"]\n";

fn run(batch: &RecordBatch, params: &str) -> RecordBatch {
    estimate("descriptives", &[("rows", batch)], params).unwrap()
}

/// The rows of a result as text, without the weights and the standard
/// deviation.
fn lines(batch: &RecordBatch) -> Vec<String> {
    (0..batch.num_rows())
        .map(|row| {
            batch
                .schema()
                .fields()
                .iter()
                .zip(batch.columns())
                .filter(|(field, _)| !["weighted", "sd"].contains(&field.name().as_str()))
                .map(|(_, column)| {
                    if column.is_null(row) {
                        "-".to_owned()
                    } else if let Some(text) = column.as_string_opt::<i32>() {
                        text.value(row).to_owned()
                    } else if let Some(count) = column.as_primitive_opt::<Int64Type>() {
                        count.value(row).to_string()
                    } else {
                        format!("{:.3}", column.as_primitive::<Float64Type>().value(row))
                    }
                })
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

fn doubles(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
    let column = batch.column_by_name(name).unwrap();
    column.as_primitive::<Float64Type>().iter().collect()
}

#[test]
fn each_cell_is_counted_over_what_it_observes() {
    // year arm | variable level | people n count share mean
    assert_eq!(
        lines(&run(&people(), PARAMS)),
        [
            "2001 a - - 4 4 - - -",
            "2001 a eligible - 4 3 2 0.667 -",
            "2001 a treated - 4 2 1 0.500 -",
            "2001 a region east 4 3 1 0.333 -",
            "2001 a region west 4 3 2 0.667 -",
            "2001 a x - 4 3 - - 5.000",
            "2001 b - - 2 2 - - -",
            "2001 b eligible - 2 2 2 1.000 -",
            "2001 b treated - 2 1 1 1.000 -",
            "2001 b x - 2 1 - - 0.500",
            "2002 a - - 2 2 - - -",
            "2002 a eligible - 2 2 0 0.000 -",
            // No one is eligible, so no one is treated among them.
            "2002 a treated - 2 0 0 - -",
            "2002 a region east 2 2 2 1.000 -",
            // 0 and 1 only, so the ones are counted too.
            "2002 a x - 2 2 1 0.500 0.500",
        ]
    );
    let sd = doubles(&run(&people(), PARAMS), "sd");
    // sd(c(2, 4, 9)) is sqrt(13).
    assert_eq!(sd[5], Some(13.0_f64.sqrt()));
    assert_eq!(sd[9], None);
    assert_eq!(sd[14], Some(0.5_f64.sqrt()));
}

#[test]
fn a_null_can_be_a_level() {
    let params = "categories = [\"region\"]\nnull_level = \"unknown\"\n";
    assert_eq!(
        lines(&run(&people(), params)),
        [
            "- - 8 8 - - -",
            "region east 8 8 3 0.375 -",
            "region west 8 8 2 0.250 -",
            "region unknown 8 8 3 0.375 -",
        ]
    );
    let params = "categories = [\"region\"]\nnull_level = \"east\"\n";
    let error = estimate("descriptives", &[("rows", &people())], params).unwrap_err();
    assert!(
        error.message.contains("has the level \"east\""),
        "{}",
        error.message
    );
}

/// [`people`] with the weights 1 to 8.
fn weighted_people() -> RecordBatch {
    let batch = people();
    let weight: ArrayRef = Arc::new(Float64Array::from_iter_values((1..9).map(f64::from)));
    let fields = batch.schema();
    RecordBatch::try_from_iter_with_nullable(
        fields
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .zip(batch.columns().iter().cloned())
            .chain([("w", weight)])
            .map(|(name, column)| (name, column, true)),
    )
    .unwrap()
}

#[test]
fn weights_move_the_shares_and_leave_the_counts() {
    let params = "by = [\"arm\"]\nflags = [\"eligible\", \"treated\"]\n\
        among = { treated = \"eligible\" }\ncategories = [\"region\"]\n";
    let plain = run(&weighted_people(), params);
    let result = run(&weighted_people(), &format!("{params}weight = \"w\"\n"));
    for name in ["arm", "variable", "level", "people", "n", "count"] {
        assert_eq!(result.column_by_name(name), plain.column_by_name(name));
    }
    assert!(doubles(&plain, "weighted").iter().all(Option::is_none));
    let (sum, share) = (doubles(&result, "weighted"), doubles(&result, "share"));
    // Arm a is everyone but the second and the seventh: weights 1, 3, 4, 5, 6, 8.
    assert_eq!(sum[0], Some(27.0));
    // Eligible is unknown for the fifth, and true for 3 and 4 of the others.
    assert_eq!((sum[1], share[1]), (Some(7.0), Some(7.0 / 22.0)));
    // Of those two the first is treated.
    assert_eq!((sum[2], share[2]), (Some(3.0), Some(3.0 / 7.0)));
    // East is 1, 4 and 6, west 3 and 8.
    assert_eq!((sum[3], share[3]), (Some(11.0), Some(11.0 / 22.0)));
    assert_eq!((sum[4], share[4]), (Some(11.0), Some(11.0 / 22.0)));
}

#[test]
fn the_order_of_the_rows_does_not_matter() {
    // Values whose plain sum depends on the order it is taken in.
    let n = 1000_u32;
    let x: Vec<f64> = (0..n)
        .map(|i| {
            (f64::from(i * 7919 % 1009) - 500.0) / 7.0 * 10_f64.powi(i32::try_from(i % 13).unwrap())
        })
        .collect();
    let of = |x: &[f64]| {
        let batch =
            RecordBatch::try_from_iter([("x", Arc::new(Float64Array::from(x.to_vec())) as _)])
                .unwrap();
        let result = run(&batch, "values = [\"x\"]\n");
        (
            doubles(&result, "mean")[1].unwrap().to_bits(),
            doubles(&result, "sd")[1].unwrap().to_bits(),
        )
    };
    let reversed: Vec<f64> = x.iter().rev().copied().collect();
    assert_ne!(
        x.iter().sum::<f64>().to_bits(),
        reversed.iter().sum::<f64>().to_bits()
    );
    assert_eq!(of(&x), of(&reversed));

    let batch = people();
    let back = UInt64Array::from_iter_values((0..8).rev());
    let reversed =
        RecordBatch::try_from_iter(batch.schema().fields().iter().zip(batch.columns()).map(
            |(field, column)| {
                (
                    field.name().clone(),
                    arrow_select::take::take(column, &back, None).unwrap(),
                )
            },
        ))
        .unwrap();
    assert_eq!(run(&batch, PARAMS), run(&reversed, PARAMS));
}

#[test]
fn a_frame_without_rows_is_one_empty_cell_and_no_levels() {
    let empty = people().slice(0, 0);
    assert_eq!(
        lines(&run(&empty, "flags = [\"treated\"]\nvalues = [\"x\"]\n")),
        ["- - 0 0 - - -", "treated - 0 0 0 - -", "x - 0 0 - - -"]
    );
    assert_eq!(run(&empty, PARAMS).num_rows(), 0);
}

#[test]
fn a_flag_no_one_is_observed_for_has_no_count() {
    let batch = RecordBatch::try_from_iter([(
        "flag",
        Arc::new(BooleanArray::from(vec![None, None])) as ArrayRef,
    )])
    .unwrap();
    assert_eq!(
        lines(&run(&batch, "flags = [\"flag\"]\n")),
        ["- - 2 2 - - -", "flag - 2 0 - - -"]
    );
}

#[test]
fn what_cannot_be_described_is_refused() {
    for (params, message) in [
        ("by = [\"region\"]", "column region has a null in row 1"),
        ("by = [\"n\"]", "n is a column of the result"),
        ("flags = [\"x\"]", "column x is Float64"),
        ("values = [\"x\", \"x\"]", "x is named twice"),
        ("weight = \"x\"", "column x has a null in row 6"),
        (
            "values = [\"x\"]\nweight = \"x\"",
            "weight: not with values",
        ),
        (
            "flags = [\"treated\"]\namong = { treated = \"eligible\" }",
            "eligible is not one of flags",
        ),
    ] {
        let error = estimate("descriptives", &[("rows", &people())], params).unwrap_err();
        assert_eq!(error.kind, Kind::Input);
        assert!(error.message.contains(message), "{}", error.message);
    }
}

#[test]
fn a_section_plans_the_columns_its_parameters_name() {
    let text = format!(
        "{EXAMPLE}\n[estimands.baseline]\nkind = \"descriptives\"\nby = [\"arm\"]\n\
         flags = [\"eligible\", \"treated\"]\namong = {{ treated = \"eligible\" }}\n\
         values = [\"x\"]\n"
    );
    let calls = plan(&spec::read(&text).unwrap(), None).unwrap();
    let call = calls.iter().find(|c| c.estimand == "baseline").unwrap();
    assert_eq!(call.columns, ["arm", "eligible", "treated", "x"]);
    assert!(!call.params.as_ref().unwrap().contains_key("seed"));
}
