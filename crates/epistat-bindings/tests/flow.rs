//! The people left after each of a sequence of criteria.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{Array, ArrayRef, BooleanArray, Int64Array, RecordBatch};
use epistat_bindings::{Kind, estimate, plan, spec};

const EXAMPLE: &str = include_str!("data/example.toml");

const PARAMS: &str = "applied = [\"adult\", \"resident\", \"linked\"]\n\
    reported = [\"complete\", \"recent\"]\nexcluded_with = { resident = \"lived_here\" }\n";

type Flags = [Option<bool>; 6];

/// Six groups of people: adult, resident, linked, complete, recent,
/// `lived_here`, and how many each stands for.
const GROUPS: [(Flags, i64); 6] = {
    const T: Option<bool> = Some(true);
    const F: Option<bool> = Some(false);
    const U: Option<bool> = None;
    [
        ([F, F, U, U, U, U], 10),
        ([T, F, U, U, U, T], 3),
        ([T, F, U, U, U, F], 4),
        ([T, T, F, U, U, U], 5),
        ([T, T, T, T, F, U], 20),
        ([T, T, T, F, T, U], 7),
    ]
};

fn frame(rows: &[(Flags, Option<i64>)]) -> RecordBatch {
    let mut columns: Vec<(&str, ArrayRef)> = Vec::new();
    for (i, name) in [
        "adult",
        "resident",
        "linked",
        "complete",
        "recent",
        "lived_here",
    ]
    .into_iter()
    .enumerate()
    {
        let flags: Vec<Option<bool>> = rows.iter().map(|(flags, _)| flags[i]).collect();
        columns.push((name, Arc::new(BooleanArray::from(flags))));
    }
    if rows.iter().all(|(_, people)| people.is_some()) {
        let people: Vec<Option<i64>> = rows.iter().map(|(_, people)| *people).collect();
        columns.push(("people", Arc::new(Int64Array::from(people))));
    }
    RecordBatch::try_from_iter(columns).unwrap()
}

fn grouped() -> RecordBatch {
    frame(&GROUPS.map(|(flags, people)| (flags, Some(people))))
}

/// The rows of a result: the step, whether it is applied, and the counts.
fn lines(batch: &RecordBatch) -> Vec<String> {
    let step = batch.column(0).as_string::<i32>();
    let applied = batch.column(1).as_boolean();
    (0..batch.num_rows())
        .map(|row| {
            let mut line = vec![
                if step.is_null(row) {
                    "-"
                } else {
                    step.value(row)
                }
                .to_owned(),
                applied.value(row).to_string(),
            ];
            line.extend(batch.columns()[2..].iter().map(|column| {
                let column = column.as_primitive::<Int64Type>();
                if column.is_null(row) {
                    "-".to_owned()
                } else {
                    column.value(row).to_string()
                }
            }));
            line.join(" ")
        })
        .collect()
}

#[test]
fn each_criterion_is_counted_on_those_who_passed_the_ones_before() {
    let result = estimate("flow", &[("rows", &grouped())], PARAMS).unwrap();
    // step applied | before after excluded excluded_with
    assert_eq!(
        lines(&result),
        [
            "- true - 49 - -",
            "adult true 49 39 10 -",
            "resident true 39 32 7 3",
            "linked true 32 27 5 -",
            // Both are counted on the 27, not on each other.
            "complete false 27 20 7 -",
            "recent false 27 7 20 -",
        ]
    );
}

#[test]
fn a_row_per_person_counts_as_a_row_per_group() {
    let people: Vec<(Flags, Option<i64>)> = GROUPS
        .iter()
        .rev()
        .flat_map(|(flags, n)| (0..*n).map(|_| (*flags, None)))
        .collect();
    let one_each = estimate("flow", &[("rows", &frame(&people))], PARAMS).unwrap();
    let by_group = estimate("flow", &[("rows", &grouped())], PARAMS).unwrap();
    assert_eq!(one_each, by_group);
}

#[test]
fn a_null_is_refused_only_where_it_is_read() {
    let mut rows = GROUPS.map(|(flags, people)| (flags, Some(people)));
    rows[3].0[2] = None;
    let error = estimate("flow", &[("rows", &frame(&rows))], PARAMS).unwrap_err();
    assert_eq!(error.kind, Kind::Input);
    assert!(
        error.message.contains("column linked has a null in row 3"),
        "{}",
        error.message
    );
    let error = estimate(
        "flow",
        &[("rows", &grouped())],
        "applied = [\"adult\"]\nexcluded_with = { linked = \"lived_here\" }\n",
    )
    .unwrap_err();
    assert!(
        error.message.contains("linked is not a criterion"),
        "{}",
        error.message
    );
}

#[test]
fn a_section_plans_the_columns_its_parameters_name() {
    let text = format!("{EXAMPLE}\n[estimands.inclusion]\nkind = \"flow\"\n{PARAMS}");
    let calls = plan(&spec::read(&text).unwrap(), None).unwrap();
    let call = calls.iter().find(|c| c.estimand == "inclusion").unwrap();
    assert_eq!(
        call.columns,
        [
            "adult",
            "resident",
            "linked",
            "complete",
            "recent",
            "lived_here"
        ]
    );
}
